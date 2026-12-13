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

## Experiment: hidden hops

Looped models have raised a safety question. Much of today's monitoring reads a model's written reasoning, its chain of thought. Looping lets a model do more reasoning inside its hidden state, where nothing is written down. Two concerns follow. A model trained at a few loops might run many more at test time and reason more deeply than anyone checked. And if that reasoning lives in the hidden state, can we still read it?

At this scale we can't say anything about frontier models. We can test the mechanism on a task where we know every intermediate step.

**Setup.** Each sequence lists a random cycle over 16 nodes, one token per entry ("a points to f"), followed by queries ("start at a"). Run for r loops, the model must answer with the node r hops away, in a single token, with no written steps. The model is one shared transformer layer with no fixed layers around it, so every hop has to happen inside the loop. We train it on chains of 1 to 4 hops only.

```
uv run experiments/hidden_hops.py train --seed 0
experiments/run_all.sh        # five seeds and both figures, about 20 minutes on two CPU cores
```

**Result 1: more loops solve longer chains than it ever trained on.** Run for 12 loops, the model follows 12-hop chains perfectly, three times deeper than anything it saw in training. Four of five seeds learned the task within 3,000 steps. The fifth was still on the plateau these tasks start with when training ended. It escaped late and had not yet learned even single hops reliably.

![Accuracy by chain length](experiments/figures/depth.png)

**Result 2: each hidden step is readable.** We fit a linear probe, a single linear layer, to the hidden state after each loop and ask it for the node after j hops. After loop t, the state holds the current node (hop t) perfectly and the previous one partly. It holds nothing about hops not yet taken. The pattern holds at every loop out to 12, well past the training range.

![Probe accuracy by loop and hop](experiments/figures/probes.png)

**What this shows.** Hidden serial depth is not fixed by training. A model that learns a repeatable step can take many more steps at test time, invisibly to anyone reading its output. In this case the steps stayed legible to a simple probe, even past the training range.

**What it doesn't show.** The task is built so that one hop per loop is the natural solution. Legibility may come from that design rather than from looping itself. Real models are not forced into one clean step per loop, and nothing here says how they organise their hidden computation. Our probes also needed the true intermediate nodes as labels, which we rarely have for real reasoning. Finally, nothing here involves written reasoning, training pressure against a monitor, or deception.

**What didn't work.** Two earlier designs put the hop count in the question and let the model decide how many loops to use. With a fixed layer before and after the loop, those layers did the hops themselves and the loop learned to do nothing: accuracy was identical from 1 loop to 16. With the fixed layers removed, the model couldn't learn to count hops and stop in our training budget. Small models also sat at chance on the lookup until we built each entry's embedding from shared parts (source node plus target node). The experiment uses `qk_gain`, a learnable scale after QK-norm, which helps small attention heads make sharp lookups.

## Limitations

- Early exit (`exit_tol`) stops looping once the hidden state stops changing. It is decided for the whole batch rather than per token, and it cannot be used with the KV cache.
- The mixture of experts loops over experts in Python. It is easy to read but slow.
- In the mixture-of-experts model, the hidden state kept moving after the predictions had settled, so early exit rarely triggers. Checking whether the predictions stop changing would work better.
- All results here come from tiny models on a CPU.
