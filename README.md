# looped-transformer

A small GPT that gets its depth by running the same layers more than once.

A normal transformer passes each token through every layer once. Here, a block of shared layers in the middle runs several times in a row. The weights stay the same on every pass. The hidden state does not, so each pass does new work. You can also choose how many passes to run when you sample, without retraining.

The code is one file, `looped_gpt.py`, in the spirit of nanoGPT.

## Architecture

```
tokens -> prelude -> core (looped r times) -> coda -> logits
```

The prelude and coda are ordinary layers that run once. The prelude turns tokens into a hidden state. The coda turns the final hidden state into next-token predictions.

The core is the looped part. On each loop it takes the current state `h` and the prelude's output `e`, and returns a new state:

```
h = Core(Adapter([h, e]))
```

Feeding `e` back in on every loop stops the state from drifting away from the input. The adapter is one linear layer that mixes the two.

The layers themselves are standard: RMSNorm, rotary position embeddings, QK-norm, SwiGLU MLPs, no biases, and tied input and output embeddings. With `--n_experts`, each MLP becomes a top-k mixture of experts with a load-balancing loss.

## Training

A few choices make the loop count something you can change at inference.

- The number of loops is random during training. Each step draws it from a Poisson distribution around `n_loops`. A model trained at one fixed depth tends to break at other depths.
- Gradients only flow through the last `bptt_loops` loops. Earlier loops run without storing activations, so memory does not grow with loop count.
- `--loop_warmup N` starts training near one loop and ramps up to `n_loops` over N steps. Early steps are cheaper, and the model is mostly learning surface statistics then anyway.

Each evaluation reports validation loss at several loop counts, so you can watch how extra loops help as training goes on.

## Quickstart

Install [uv](https://docs.astral.sh/uv/), then:

```
uv sync
curl -O https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
uv run looped_gpt.py --data input.txt --out ckpt.pt
uv run sample.py --ckpt ckpt.pt --loops 1 4 8
```

For the mixture-of-experts version:

```
uv run looped_gpt.py --data input.txt --n_experts 8 --out moe.pt
```

The defaults train a model of about 7M parameters. That is slow on a CPU. For a quick run, try `--n_embd 128 --n_head 4 --block_size 64 --batch_size 32 --steps 1500 --lr 2e-3`.

`sample.py` uses the same random seed for every loop count. The samples start out identical and only split where extra loops change a prediction.

## What to expect

We trained the quick configuration above for 1,500 steps on CPU: 1 prelude layer, 2 core layers, 1 coda layer, and 4 loops on average. Validation loss at different loop counts:

| Model | 1 loop | 4 loops | 8 loops |
|---|---|---|---|
| Dense, 0.9M params | 1.652 | 1.621 | 1.621 |
| 8 experts, top-2, 2.7M params | 1.642 | 1.612 | 1.612 |

Going from one loop to two helps, and the gain stops at about four. Eight loops is twice the training average, and the loss does not get worse there. Predicting Shakespeare one character at a time does not need many steps of reasoning, so you should see bigger gaps on tasks such as arithmetic or multi-hop lookups.

The mixture-of-experts run was stable over this short run. Loss fell smoothly, gradient norms settled around 0.5, and no expert collapsed. That is weak evidence for longer or larger runs.

Generation uses a KV cache, which stores each layer's keys and values so earlier tokens are not recomputed. Each loop of the core needs its own cache entry, because each loop sees a different hidden state. In our tests the cache made generation 2 to 3 times faster at a 64-token context and about 8 times faster at 600 tokens, with identical output.

## Limitations

- Early exit (`exit_tol`) stops looping once the hidden state stops changing. It is decided for the whole batch rather than per token, and it cannot be used with the KV cache.
- The mixture of experts loops over experts in Python. It is easy to read but slow.
- In the mixture-of-experts model, the hidden state kept moving after the predictions had settled, so early exit rarely triggers. Checking whether the predictions stop changing would work better.
- All results here come from tiny models on a CPU.
