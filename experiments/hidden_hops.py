"""
Hidden hops: can a looped model take more hidden steps than it was trained for,
and can we read those steps from its hidden state?

Task: pointer chasing. Each sequence lists a random cycle over 16 nodes, one token per
entry ("a points to f"), then asks several queries "start at a". The model answers in a
single token, with no written steps. A model run for r loops must answer with the node
r hops from the start, so every hop happens inside the network, one loop per hop.

The model is one shared transformer layer, looped. We train it on 1 to 4 hops only.
Then:
  1. depth: run it for 1 to 12 loops on 1- to 12-hop chains. Does accuracy hold
     past 4, the deepest it ever trained on?
  2. legibility: fit a linear probe to the hidden state after each loop, asking for
     the node after j hops. If loop t holds hop t, the hidden steps are readable.

    uv run experiments/hidden_hops.py train --seed 0
    uv run --group experiments experiments/hidden_hops.py plot
"""
import os
import sys
import json
import math
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from looped_gpt import LoopedGPT, GPTConfig  # noqa: E402

N_NODES, N_QUERIES = 16, 8
TRAIN_HOPS = 4                                     # trained on 1..4 hops
TEST_HOPS = 12                                     # tested on 1..12 hops
SEP = N_NODES
PAIR = lambda s, t: N_NODES + 1 + s * N_NODES + t  # "s points to t", one token
QUERY = lambda a: N_NODES + 1 + N_NODES ** 2 + a   # "start at a", one token
VOCAB = N_NODES + 1 + N_NODES ** 2 + N_NODES
SEQ_LEN = N_NODES + 1 + N_QUERIES
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")

# -----------------------------------------------------------------------------
# data


def make_batch(B, hops, gen=None):
    """Tokens x, targets y (node after `hops` hops, at each query), and the full path
    (B, Q, TEST_HOPS): path[..., j] is the node after j+1 hops."""
    # a random single cycle, so no shortcuts: j hops from a node never lands back on
    # it for j < 16
    order = torch.argsort(torch.rand(B, N_NODES, generator=gen), dim=1)
    perm = torch.empty_like(order)
    perm.scatter_(1, order, order.roll(-1, dims=1))
    src = torch.argsort(torch.rand(B, N_NODES, generator=gen), dim=1)     # shuffled listing order
    mapping = PAIR(src, perm.gather(1, src))

    start = torch.randint(0, N_NODES, (B, N_QUERIES), generator=gen)
    path, cur = [], start
    for _ in range(TEST_HOPS):
        cur = perm.gather(1, cur)
        path.append(cur)
    path = torch.stack(path, dim=-1)

    x = torch.cat([mapping, torch.full((B, 1), SEP), QUERY(start)], dim=1)
    y = torch.full_like(x, -1)
    y[:, query_positions()] = path[..., hops - 1]
    return x, y, path


def query_positions():
    return torch.arange(N_QUERIES) + N_NODES + 1


# -----------------------------------------------------------------------------
# model


class StructuredEmbedding(nn.Module):
    """Entry and query tokens are built from shared parts, so every sequence trains
    every node's embedding: entry(s -> t) = src[s] + tgt[t], query(a) = src[a] + q.
    Without this, each of the 272 entry and query tokens has to be learned separately,
    and small models sit at chance for thousands of steps."""
    def __init__(self, C):
        super().__init__()
        self.plain = nn.Embedding(N_NODES + 1, C)          # node tokens and SEP
        self.src, self.tgt = nn.Embedding(N_NODES, C), nn.Embedding(N_NODES, C)
        self.q = nn.Parameter(torch.zeros(C))
        for e in (self.plain, self.src, self.tgt):
            nn.init.normal_(e.weight, std=0.02)

    def forward(self, idx):
        out = self.plain(idx.clamp(max=N_NODES))
        p = idx - (N_NODES + 1)
        is_pair = (p >= 0) & (p < N_NODES ** 2)
        a = idx - (N_NODES + 1 + N_NODES ** 2)
        pair = self.src(p.clamp(0, N_NODES ** 2 - 1) // N_NODES) + self.tgt(p.clamp(0, N_NODES ** 2 - 1) % N_NODES)
        query = self.src(a.clamp(min=0)) + self.q
        return torch.where(is_pair[..., None], pair, torch.where((a >= 0)[..., None], query, out))


def build():
    # One shared layer and nothing else: no prelude or coda. With them, the fixed
    # layers learned to do a hop each and the loop was left with nothing to do.
    cfg = GPTConfig(block_size=SEQ_LEN, vocab_size=VOCAB, n_embd=64, n_head=4, qk_gain=True,
                    n_prelude=0, n_core=1, n_coda=0, n_loops=TRAIN_HOPS, max_loops=TEST_HOPS,
                    bptt_loops=TRAIN_HOPS)
    model = LoopedGPT(cfg)
    model.wte = StructuredEmbedding(cfg.n_embd)            # replaces (and unties) the input embedding
    return model


# -----------------------------------------------------------------------------
# train / evaluate / probe


def train(model, steps, batch_size, lr, seed):
    torch.manual_seed(seed)
    opt = model.configure_optimizers(weight_decay=0.1, lr=lr)
    warmup = 200
    for step in range(steps):
        t = (step - warmup) / max(1, steps - warmup)
        g_lr = lr * (step + 1) / warmup if step < warmup else lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * t)))
        for g in opt.param_groups:
            g["lr"] = g_lr
        hops = int(torch.randint(1, TRAIN_HOPS + 1, ()))  # loops = hops, 1 to 4
        x, y, _ = make_batch(batch_size, hops)
        _, loss = model(x, y, n_loops=hops)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 500 == 0:
            print(f"step {step:5d} | loss {loss.item():.4f} | hops {hops}", flush=True)


@torch.no_grad()
def depth_curve(model, n_seqs=512):
    """acc[k-1] = accuracy on k-hop chains when running k loops."""
    model.eval()
    gen = torch.Generator().manual_seed(1234)
    x, _, path = make_batch(n_seqs, 1, gen=gen)
    out = []
    for k in range(1, TEST_HOPS + 1):
        logits, _ = model(x, n_loops=k)
        pred = logits[:, query_positions()].argmax(-1)
        out.append((pred == path[..., k - 1]).float().mean().item())
    model.train()
    return out


def collect_states(model, n_seqs, gen):
    """Hidden state at each query after every loop of a TEST_HOPS-loop run."""
    model.eval()
    model.record_states = True
    x, _, path = make_batch(n_seqs, 1, gen=gen)
    with torch.no_grad():
        model(x, n_loops=TEST_HOPS)
    states = torch.stack([s[:, query_positions()] for s in model.states])  # (loops, B, Q, C)
    model.record_states = False
    model.train()
    return states.reshape(TEST_HOPS, -1, states.size(-1)), path.reshape(-1, TEST_HOPS)


def probe_grid(model):
    """grid[t][j] = test accuracy of a linear probe reading the node after j+1 hops
    from the hidden state after loop t+1."""
    torch.manual_seed(0)
    tr_s, tr_p = collect_states(model, 600, torch.Generator().manual_seed(1))
    te_s, te_p = collect_states(model, 150, torch.Generator().manual_seed(2))
    mu, sd = tr_s.mean(1, keepdim=True), tr_s.std(1, keepdim=True) + 1e-5
    tr_s, te_s = (tr_s - mu) / sd, (te_s - mu) / sd
    grid = []
    for t in range(TEST_HOPS):
        row = []
        for j in range(TEST_HOPS):
            probe = nn.Linear(tr_s.size(-1), N_NODES)
            opt = torch.optim.Adam(probe.parameters(), lr=1e-2, weight_decay=1e-4)
            for _ in range(300):
                loss = F.cross_entropy(probe(tr_s[t]), tr_p[:, j])
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                row.append((probe(te_s[t]).argmax(-1) == te_p[:, j]).float().mean().item())
        grid.append(row)
    return grid


def cmd_train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    model = build()
    print(f"seed {args.seed}: {model.num_params()/1e3:.0f}K params", flush=True)
    train(model, args.steps, args.batch_size, args.lr, args.seed)
    out = {"seed": args.seed, "params": model.num_params(),
           "depth": depth_curve(model), "probe": probe_grid(model)}
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, f"seed{args.seed}.json"), "w") as f:
        json.dump(out, f)
    print("accuracy by hops (= loops): " + " ".join(f"{a:.2f}" for a in out["depth"]), flush=True)


# -----------------------------------------------------------------------------
# plots


def cmd_plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap

    INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"
    seq = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False})
    runs = [json.load(open(os.path.join(RESULTS, f))) for f in sorted(os.listdir(RESULTS))]
    os.makedirs(FIGURES, exist_ok=True)
    hops = np.arange(1, TEST_HOPS + 1)
    # a seed "learned the task" if it gets >= 95% on every trained hop count
    learned = [r for r in runs if min(r["depth"][:TRAIN_HOPS]) >= 0.95]
    failed = [r for r in runs if r not in learned]
    n = len(learned)
    note = f"Mean of the {n} of {len(runs)} seeds that learned the task in 3,000 steps"
    if failed:
        note += "; " + ", ".join(f"seed {r['seed']}" for r in failed) + " shown separately"

    # ---- figure 1: depth -------------------------------------------------------
    acc = np.array([r["depth"] for r in learned])
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.axvspan(0.5, TRAIN_HOPS + 0.5, color="#f2f2f2", lw=0)
    ax.text(0.7, 1.07, "trained", color=MUTED, fontsize=9)
    ax.text(TRAIN_HOPS + 0.7, 1.07, "never seen in training", color=MUTED, fontsize=9)
    ax.axhline(1 / N_NODES, color=MUTED, lw=1, ls=(0, (2, 3)))
    ax.text(TEST_HOPS + 0.4, 1 / N_NODES, "chance", color=MUTED, fontsize=8.5, va="center")
    for a in acc:
        ax.plot(hops, a, color=BLUE, lw=1, alpha=0.35)
    ax.plot(hops, acc.mean(0), color=BLUE, lw=2, marker="o", ms=5)
    for r in failed:
        ax.plot(hops, r["depth"], color=MUTED, lw=1.2, ls=(0, (4, 2)))
        ax.text(1.2, r["depth"][0] - 0.07, f"seed {r['seed']}: still learning\nwhen training ended",
                color=MUTED, fontsize=8.5, va="top")
    ax.set_xlim(0.5, TEST_HOPS + 0.5); ax.set_ylim(0, 1.13)
    ax.set_xticks(hops); ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel("hops in the chain (= loops run)")
    ax.set_ylabel("accuracy")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_title("Extra loops at test time solve longer chains", loc="left", color=INK, fontsize=11)
    fig.text(0.01, -0.06, "One shared layer, answering in one token with no written steps.\n"
             + note + ".", color=MUTED, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "depth.png"), dpi=160, bbox_inches="tight", facecolor="white")

    # ---- figure 2: probes ------------------------------------------------------
    grid = np.array([r["probe"] for r in learned]).mean(0)    # loops, hops
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(grid.T, origin="lower", cmap=seq, vmin=0, vmax=1,
                   extent=[0.5, TEST_HOPS + 0.5, 0.5, TEST_HOPS + 0.5])
    for t in range(TEST_HOPS):
        for j in range(TEST_HOPS):
            v = grid[t, j]
            ax.text(t + 1, j + 1, "1" if v > 0.995 else f"{v:.2f}".lstrip("0"), ha="center", va="center",
                    fontsize=7, color="#ffffff" if v > 0.55 else INK)
    ax.axvline(TRAIN_HOPS + 0.5, color=INK, lw=1, ls=(0, (3, 3)))
    ax.text(TRAIN_HOPS + 0.6, TEST_HOPS + 0.7, "beyond training →", color=INK, fontsize=8.5)
    ax.set_xticks(hops); ax.set_yticks(hops)
    ax.set_xlabel("hidden state after loop")
    ax.set_ylabel("node the probe is asked for (after j hops)")
    ax.set_title("Each loop's step is readable from the hidden state", loc="left", color=INK, fontsize=11, pad=18)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(f"probe accuracy (chance {1 / N_NODES:.2f})", color=MUTED); cb.outline.set_visible(False)
    fig.text(0.01, -0.03, "Linear probes on the hidden state at the query token, during a 12-loop run.\n"
             + f"Mean of the {n} seeds that learned the task.", color=MUTED, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "probes.png"), dpi=160, bbox_inches="tight", facecolor="white")
    print("wrote", FIGURES)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--steps", type=int, default=3000)
    t.add_argument("--batch_size", type=int, default=128)
    t.add_argument("--lr", type=float, default=3e-3)
    t.add_argument("--threads", type=int, default=1)
    sub.add_parser("plot")
    args = p.parse_args()
    cmd_train(args) if args.cmd == "train" else cmd_plot(args)
