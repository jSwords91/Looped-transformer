"""
looped_gpt.py

A nanoGPT-style looped transformer, in a single file:

    tokens -> [prelude: unique layers] -> [core: shared layers, looped r times] -> [coda: unique layers] -> logits

The core block reuses the same weights each loop. What changes between loops is the
latent state h. The prelude output e is re-injected every iteration, so the core is
effectively learning one step of an iterative algorithm:

    h_{t+1} = Core(Adapter([h_t, e]))

Modern-ish touches: RMSNorm (no learnable params), RoPE, QK-norm, SwiGLU, no biases,
tied embeddings, optional top-k MoE in every block, a randomized loop count during
training, truncated backprop through loops, and convergence-based early exit at inference.

Train (char-level, e.g. tiny shakespeare):
    uv run looped_gpt.py --data input.txt
"""

import math
import time
import argparse
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------------------------------------------------------------
# config


@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304
    n_embd: int = 768
    n_head: int = 12
    n_prelude: int = 2      # unique layers in
    n_core: int = 4         # shared layers, looped
    n_coda: int = 2         # unique layers out
    n_loops: int = 4        # mean number of loops (train) / default (inference)
    max_loops: int = 16     # cap on sampled loop count during training
    bptt_loops: int = 4     # backprop only through the last k loops (memory stays O(k))
    n_experts: int = 0      # 0 = dense SwiGLU MLP, >0 = top-k MoE
    top_k: int = 2
    aux_loss_coef: float = 0.01
    rope_base: float = 10000.0
    qk_gain: bool = False   # learnable gain after QK-norm; helps sharp lookups when heads are small


# -----------------------------------------------------------------------------
# building blocks


def norm(x):
    # parameter-free RMSNorm
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


def rope_cache(T, head_dim, base):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    freqs = torch.outer(torch.arange(T).float(), inv_freq)       # (T, hd/2)
    return freqs.cos()[None, None], freqs.sin()[None, None]      # (1, 1, T, hd/2)


def apply_rope(x, cos, sin):
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).type_as(x)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        # QK-norm caps attention logits at sqrt(head_dim); a gain lets the model sharpen them
        self.gain = nn.Parameter(torch.ones(self.head_dim)) if cfg.qk_gain else None

    def forward(self, x, cos, sin, kv=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, self.head_dim).transpose(1, 2) for t in (q, k, v))
        q, k = norm(q), norm(k)                                   # QK-norm: keeps logits sane across loops
        if self.gain is not None:
            q = q * self.gain
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if kv is not None:                                        # KV cache: [k, v] slot for this layer call
            if kv[0] is not None:
                k, v = torch.cat([kv[0], k], dim=2), torch.cat([kv[1], v], dim=2)
            kv[0], kv[1] = k, v
        # prefill (T > 1) is causal; single-token decode attends to the whole cache
        y = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class MLP(nn.Module):
    """SwiGLU"""
    def __init__(self, n_embd, hidden):
        super().__init__()
        self.gate_up = nn.Linear(n_embd, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, n_embd, bias=False)

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class MoE(nn.Module):
    """Token-choice top-k MoE. Readable, not fast: loops over experts."""
    def __init__(self, cfg):
        super().__init__()
        self.n_experts, self.top_k = cfg.n_experts, cfg.top_k
        hidden = _round(4 * cfg.n_embd * 2 / 3 / cfg.top_k)      # keep active FLOPs ~ one dense MLP
        self.router = nn.Linear(cfg.n_embd, cfg.n_experts, bias=False)
        self.experts = nn.ModuleList([MLP(cfg.n_embd, hidden) for _ in range(cfg.n_experts)])

    def forward(self, x):
        B, T, C = x.shape
        x = x.view(-1, C)
        logits = self.router(x)                                   # (N, E)
        weights, idx = logits.topk(self.top_k, dim=-1)            # (N, k)
        weights = F.softmax(weights, dim=-1)
        out = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            tok, slot = (idx == e).nonzero(as_tuple=True)
            if tok.numel():
                out.index_add_(0, tok, weights[tok, slot, None] * expert(x[tok]))
        # Switch-style load-balancing loss: fraction routed * mean router prob
        frac = F.one_hot(idx, self.n_experts).float().sum(1).mean(0) / self.top_k
        prob = F.softmax(logits, dim=-1).mean(0)
        aux = self.n_experts * (frac * prob).sum()
        self.last_load = frac.detach()                            # for monitoring
        return out.view(B, T, C), aux


def _round(n, multiple=64):
    return int(multiple * math.ceil(n / multiple))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn = Attention(cfg)
        self.moe = cfg.n_experts > 0
        self.mlp = MoE(cfg) if self.moe else MLP(cfg.n_embd, _round(4 * cfg.n_embd * 2 / 3))

    def forward(self, x, cos, sin, kv=None):
        x = x + self.attn(norm(x), cos, sin, kv)
        if self.moe:
            m, aux = self.mlp(norm(x))
        else:
            m, aux = self.mlp(norm(x)), x.new_zeros(())
        return x + m, aux


# -----------------------------------------------------------------------------
# the model


class LoopedGPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.prelude = nn.ModuleList([Block(cfg) for _ in range(cfg.n_prelude)])
        self.adapter = nn.Linear(2 * cfg.n_embd, cfg.n_embd, bias=False)   # input injection
        self.core = nn.ModuleList([Block(cfg) for _ in range(cfg.n_core)])
        self.coda = nn.ModuleList([Block(cfg) for _ in range(cfg.n_coda)])
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.wte.weight = self.lm_head.weight                              # weight tying

        cos, sin = rope_cache(cfg.block_size, cfg.n_embd // cfg.n_head, cfg.rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        # init: residual projections scaled by the *effective* depth, since the core runs many times
        eff_depth = cfg.n_prelude + cfg.n_core * cfg.n_loops + cfg.n_coda
        for name, p in self.named_parameters():
            if p.dim() < 2:
                continue
            std = 0.02
            if name.endswith("proj.weight") or name.endswith("down.weight"):
                std = 0.02 / math.sqrt(2 * eff_depth)
            torch.nn.init.normal_(p, mean=0.0, std=std)

    record_states = False  # set True to keep the hidden state after every core block call in self.states

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def sample_loops(self, mean=None):
        # Poisson around the mean, at least 1. Variable depth at train time is what
        # lets you dial loops up or down at test time without the model falling apart.
        mean = self.cfg.n_loops if mean is None else mean
        r = int(torch.poisson(torch.tensor(float(mean - 1))).item()) + 1
        return min(r, self.cfg.max_loops)

    def forward(self, idx, targets=None, n_loops=None, exit_tol=None, kv_cache=None, pos=0):
        cfg = self.cfg
        B, T = idx.shape
        assert pos + T <= cfg.block_size
        assert kv_cache is None or exit_tol is None, "KV cache needs a fixed loop count"
        cos, sin = self.cos[:, :, pos:pos + T], self.sin[:, :, pos:pos + T]
        # every block *call* gets its own cache slot: the core's layers see a different
        # input on each loop, so loop 1 and loop 3 of the same weights need separate K/V
        slots = iter(kv_cache) if kv_cache is not None else None
        kv = lambda: next(slots) if slots is not None else None
        aux, n_aux = idx.new_zeros((), dtype=torch.float), 0

        # 1) prelude: unique layers, run once
        x = self.wte(idx)
        for block in self.prelude:
            x, a = block(x, cos, sin, kv()); aux, n_aux = aux + a, n_aux + 1
        e = norm(x)                                    # the "problem statement", re-injected each loop

        # 2) core: shared layers, run r times
        if n_loops is None:
            n_loops = self.sample_loops() if self.training else cfg.n_loops
        n_nograd = max(0, n_loops - cfg.bptt_loops) if self.training else 0
        h = torch.zeros_like(e)                        # initial latent state
        self.states = []
        self.loops_used = 0
        for i in range(n_loops):
            with torch.set_grad_enabled(torch.is_grad_enabled() and i >= n_nograd):
                h_prev = h
                h = self.adapter(torch.cat([h, e], dim=-1))
                for block in self.core:
                    h, a = block(h, cos, sin, kv()); aux, n_aux = aux + a, n_aux + 1
                    if self.record_states:                # for probing experiments
                        self.states.append(h.detach())
            self.loops_used = i + 1
            # early exit once the state stops moving (a fixed point). Batch-level here;
            # a production version would halt per token.
            if exit_tol is not None and i > 0:
                delta = (h - h_prev).norm() / (h.norm() + 1e-6)
                if delta.item() < exit_tol:
                    break

        # 3) coda: unique layers, run once
        x = h
        for block in self.coda:
            x, a = block(x, cos, sin, kv()); aux, n_aux = aux + a, n_aux + 1
        logits = self.lm_head(norm(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
            self.last_aux = (aux / n_aux).detach()
            if cfg.n_experts > 0:
                loss = loss + cfg.aux_loss_coef * aux / n_aux
        return logits, loss

    def configure_optimizers(self, weight_decay, lr, betas=(0.9, 0.95)):
        params = [p for p in self.parameters() if p.requires_grad]
        decay = [p for p in params if p.dim() >= 2]
        no_decay = [p for p in params if p.dim() < 2]
        groups = [{"params": decay, "weight_decay": weight_decay},
                  {"params": no_decay, "weight_decay": 0.0}]
        return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=torch.cuda.is_available())

    def _sample(self, logits, temperature, top_k):
        logits = logits[:, -1, :] / temperature
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")
        return torch.multinomial(F.softmax(logits, dim=-1), 1)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, n_loops=None,
                 exit_tol=None, use_cache=True):
        cfg = self.cfg
        if not use_cache or exit_tol is not None:
            # nanoGPT-style: recompute the full context every token
            for _ in range(max_new_tokens):
                logits, _ = self(idx[:, -cfg.block_size:], n_loops=n_loops, exit_tol=exit_tol)
                idx = torch.cat([idx, self._sample(logits, temperature, top_k)], dim=1)
            return idx

        n_loops = n_loops or cfg.n_loops
        n_slots = cfg.n_prelude + cfg.n_core * n_loops + cfg.n_coda

        def prefill(ctx):
            cache = [[None, None] for _ in range(n_slots)]
            logits, _ = self(ctx, n_loops=n_loops, kv_cache=cache, pos=0)
            return logits, cache, ctx.size(1)

        logits, cache, pos = prefill(idx[:, -cfg.block_size:])
        for i in range(max_new_tokens):
            nxt = self._sample(logits, temperature, top_k)
            idx = torch.cat([idx, nxt], dim=1)
            if i == max_new_tokens - 1:
                break
            if pos >= cfg.block_size:           # window full: re-prefill on the cropped context
                logits, cache, pos = prefill(idx[:, -cfg.block_size:])
            else:                               # one new token through every cached layer call
                logits, _ = self(nxt, n_loops=n_loops, kv_cache=cache, pos=pos)
                pos += 1
        return idx


# -----------------------------------------------------------------------------
# training: char-level on any text file


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="input.txt")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--block_size", type=int, default=256)
    p.add_argument("--n_embd", type=int, default=384)
    p.add_argument("--n_head", type=int, default=6)
    p.add_argument("--n_prelude", type=int, default=1)
    p.add_argument("--n_core", type=int, default=2)
    p.add_argument("--n_coda", type=int, default=1)
    p.add_argument("--n_loops", type=int, default=4)
    p.add_argument("--bptt_loops", type=int, default=4)
    p.add_argument("--n_experts", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--eval_iters", type=int, default=50)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--out", default="ckpt.pt")
    p.add_argument("--loop_warmup", type=int, default=0, help="steps to ramp mean loops from 1 to n_loops")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True               # TF32 matmuls on Ampere+
    torch.backends.cudnn.allow_tf32 = True
    text = open(args.data, encoding="utf-8").read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    def get_batch(split):
        d = train_data if split == "train" else val_data
        ix = torch.randint(len(d) - args.block_size - 1, (args.batch_size,))
        x = torch.stack([d[i:i + args.block_size] for i in ix])
        y = torch.stack([d[i + 1:i + 1 + args.block_size] for i in ix])
        return x.to(args.device), y.to(args.device)

    cfg = GPTConfig(block_size=args.block_size, vocab_size=len(chars), n_embd=args.n_embd,
                    n_head=args.n_head, n_prelude=args.n_prelude, n_core=args.n_core,
                    n_coda=args.n_coda, n_loops=args.n_loops, bptt_loops=args.bptt_loops,
                    n_experts=args.n_experts)
    model = LoopedGPT(cfg).to(args.device)
    n_layers = cfg.n_prelude + cfg.n_core + cfg.n_coda
    eff = cfg.n_prelude + cfg.n_core * cfg.n_loops + cfg.n_coda
    print(f"params: {model.num_params()/1e6:.2f}M | layers of weights: {n_layers} | "
          f"effective depth at {cfg.n_loops} loops: {eff}")

    opt = model.configure_optimizers(weight_decay=0.1, lr=args.lr)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        t = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))

    @torch.no_grad()
    def evaluate(loop_counts):
        model.eval()
        out = {}
        for r in loop_counts:
            torch.manual_seed(0)  # same batches for every r
            losses = [model(*get_batch("val"), n_loops=r)[1].item() for _ in range(args.eval_iters)]
            out[r] = sum(losses) / len(losses)
        model.train()
        return out

    loop_grid = sorted({1, 2, cfg.n_loops, 2 * cfg.n_loops})
    ctx = (torch.autocast("cuda", dtype=torch.bfloat16) if args.device == "cuda"
           else torch.autocast("cpu", enabled=False))
    t0 = time.time()
    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            res = evaluate(loop_grid)
            print(f"step {step:5d} | val loss by loops: " +
                  "  ".join(f"r={r}: {l:.3f}" for r, l in res.items()) +
                  f" | {time.time()-t0:.0f}s")
        if step == args.steps:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x, y = get_batch("train")
        mean_loops = cfg.n_loops
        if args.loop_warmup and step < args.loop_warmup:    # cheap shallow steps early in training
            mean_loops = 1 + (cfg.n_loops - 1) * step / args.loop_warmup
        with ctx:
            _, loss = model(x, y, n_loops=model.sample_loops(mean_loops))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            msg = f"step {step:5d} | loss {loss.item():.4f} | gnorm {gnorm.item():.2f} | loops {model.loops_used}"
            if cfg.n_experts > 0:
                loads = torch.stack([m.last_load for m in model.modules() if isinstance(m, MoE)])
                msg += f" | aux {model.last_aux.item():.3f} | max expert load {loads.max().item():.2f}"
            print(msg)

    torch.save({"model": model.state_dict(), "cfg": cfg, "chars": chars}, args.out)

    model.eval()
    start = torch.tensor([[stoi["\n"]]], device=args.device)
    out = model.generate(start, 300, top_k=50, n_loops=2 * cfg.n_loops)
    print("".join(chars[i] for i in out[0].tolist()))
