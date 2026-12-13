"""
Sample from a trained checkpoint at different loop counts.

    uv run sample.py --ckpt ckpt.pt --prompt "ROMEO:" --loops 1 4 8
"""
import argparse
import torch
from looped_gpt import LoopedGPT, GPTConfig  # noqa: F401  (GPTConfig needed to unpickle cfg)

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="ckpt.pt")
p.add_argument("--prompt", default="ROMEO:")
p.add_argument("--loops", type=int, nargs="+", default=[1, 4, 8])
p.add_argument("--tokens", type=int, default=200)
p.add_argument("--temperature", type=float, default=0.8)
p.add_argument("--top_k", type=int, default=40)
p.add_argument("--seed", type=int, default=42)
args = p.parse_args()

ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
model = LoopedGPT(ck["cfg"])
model.load_state_dict(ck["model"])
model.eval()
chars = ck["chars"]
stoi = {c: i for i, c in enumerate(chars)}
start = torch.tensor([[stoi[c] for c in args.prompt + "\n" if c in stoi]])

for r in args.loops:
    torch.manual_seed(args.seed)  # same seed, so samples only diverge where loops change a prediction
    out = model.generate(start, args.tokens, temperature=args.temperature, top_k=args.top_k, n_loops=r)
    print(f"===== loops={r} =====")
    print("".join(chars[i] for i in out[0].tolist()))
    print()
