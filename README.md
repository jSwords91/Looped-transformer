# looped-transformer

A small GPT in which a block of layers in the middle runs several times in a row, with the same weights each time. You can change the number of runs (loops) when you sample, without retraining.

The model and training code are in one file, `looped_gpt.py`, written in the style of nanoGPT.

## Architecture

```
tokens -> prelude -> core (looped r times) -> coda -> logits
```

The prelude and coda are ordinary layers that run once. The prelude turns tokens into a hidden state. The coda turns the final hidden state into next-token predictions.

The core is the looped part. On each loop it takes the current state `h` and the prelude's output `e`, and returns a new state:

```
h = Core(Adapter([h, e]))
```

The adapter is one linear layer. Passing `e` in on every loop keeps the original input available to each loop.

The layers use RMSNorm, rotary position embeddings, QK-norm, SwiGLU MLPs, no biases, and tied input and output embeddings. With `--n_experts`, each MLP is replaced by a top-k mixture of experts with a load-balancing loss.

## Training

- The number of loops changes from step to step. Each step draws it from a Poisson distribution around `n_loops`, so the model is trained to work at more than one depth.
- Gradients only flow through the last `bptt_loops` loops. Earlier loops run without storing activations, so memory use does not grow with the number of loops.
- `--loop_warmup N` starts training at about one loop and increases to `n_loops` over the first N steps, which makes early steps cheaper.

Each evaluation reports validation loss at several loop counts.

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

The defaults train a model of about 7M parameters, which is slow on a CPU. For a quick run, use `--n_embd 128 --n_head 4 --block_size 64 --batch_size 32 --steps 1500 --lr 2e-3`.

`sample.py` uses the same random seed for every loop count, so differences between samples come from the loop count.

## Results on Shakespeare

We trained the quick configuration for 1,500 steps on a CPU, with 1 prelude layer, 2 core layers, 1 coda layer and 4 loops on average. Validation loss:

| Model | 1 loop | 4 loops | 8 loops |
|---|---|---|---|
| Dense, 0.9M params | 1.652 | 1.621 | 1.621 |
| 8 experts, top-2, 2.7M params | 1.642 | 1.612 | 1.612 |

Loss improved from 1 to 4 loops and stayed the same at 8. Character-level Shakespeare probably needs few sequential steps, so this is a small effect.

In the mixture-of-experts run, loss fell without spikes, gradient norms settled around 0.5, and every expert kept receiving tokens. The run was short, so this says little about longer or larger runs.

Generation uses a KV cache, which stores each layer's keys and values so earlier tokens are not recomputed. Each loop of the core has its own cache entry, because each loop sees a different hidden state. The cache made generation 2 to 3 times faster at a 64-token context and about 8 times faster at 600 tokens, with identical output.

## Experiment: hidden hops

### Why

Some AI safety work relies on reading a model's written reasoning. A looped model can do more computation in its hidden state before writing anything. We wanted to check two things on a toy problem:

1. If a model is trained with a few loops, can it run more loops at test time and solve problems that need more steps?
2. Can a simple probe read the intermediate steps from the hidden state?

### What we did

1. **Task.** Each sequence lists a random cycle over 16 nodes, one token per entry ("a points to f"). It then has 8 queries of the form "start at a". The model answers each query with a single token. There are no intermediate tokens in the sequence.
2. **Rule.** When the model is run for r loops, the correct answer is the node r hops from the start. So the number of hops is set by the number of loops, not by the query.
3. **Model.** One shared transformer layer (83K parameters), looped. There are no prelude or coda layers, so all hops have to happen inside the loop.
4. **Training.** Each training step picks r between 1 and 4 and trains on r-hop answers. Training runs for 3,000 steps. We trained 5 seeds.
5. **Depth test.** We ran each trained model for 1 to 12 loops and measured accuracy on the matching 1- to 12-hop answers. Hops 5 to 12 never appear in training.
6. **Probe test.** We ran each model for 12 loops and saved the hidden state at the query tokens after every loop. For each loop t and hop j, we trained a linear classifier (a probe) on 4,800 states to predict the node after j hops, and measured its accuracy on 1,200 held-out states. Chance is 1 in 16.

To reproduce:

```
uv run experiments/hidden_hops.py train --seed 0
experiments/run_all.sh        # all five seeds and both figures, about 20 minutes on two CPU cores
```

### Results

Four of the five seeds learned the task. Seed 4 was still learning when training stopped and had 68% accuracy on 1-hop answers. We report it separately and leave it out of the averages.

**Depth.** The four seeds that learned the task were 100% accurate at every chain length from 1 to 12 hops. The model was trained on up to 4 hops, so running more loops let it answer chains three times longer.

![Accuracy by chain length](experiments/figures/depth.png)

**Probes.** After loop t, a probe could read the node after t hops and the node after t − 1 hops with 100% accuracy, and the node after t − 2 hops with about 60% accuracy. Probes for nodes three or more hops back, and for hops not yet taken, were at or near chance (6 to 10%). This was the same at every loop up to 12, including loops 5 to 12, which the model never ran in training.

![Probe accuracy by loop and hop](experiments/figures/probes.png)

### What this means

In this setup, a model trained to take up to 4 hidden steps took 12 when run for 12 loops, and each step could be read from the hidden state with a linear probe.

These results are limited:

- The task is designed so that one hop per loop is the obvious solution. A larger model trained on ordinary text has no such structure, and its hidden steps may be harder to read.
- The probes were trained with the correct intermediate nodes as labels. For real reasoning, those labels are usually not available.
- The model is tiny and the task is synthetic. Nothing here tests written reasoning, training against a monitor, or deception.

### What didn't work

We tried two other designs first.

- **Hop count in the query, with a prelude and coda.** The query said how many hops to take, and the model could use any number of loops. The prelude, core and coda each learned to do one hop, and the loop added nothing: accuracy was the same from 1 to 16 loops, and chains longer than 3 hops failed.
- **Hop count in the query, no prelude or coda.** The model did not learn to count hops and stop within our training budget.

Two changes were also needed to get any learning at all. With a separate embedding for each of the 256 possible entries, models stayed at chance for the 2,500 steps we tried, so the experiment builds each entry's embedding from a source-node part and a target-node part. It also sets `qk_gain`, a learnable scale after QK-norm. Without it, QK-norm limits how sharply small attention heads can focus on one token.

## Limitations

- Early exit (`exit_tol`) stops looping once the hidden state stops changing. It is decided for the whole batch rather than per token, and it cannot be used with the KV cache.
- The mixture of experts loops over experts in Python, which is slow.
- In the mixture-of-experts model, the hidden state kept changing after the predictions had stopped changing, so early exit rarely triggered. Checking the predictions instead of the hidden state would work better.
- All results come from small models trained on a CPU.
