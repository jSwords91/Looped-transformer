#!/usr/bin/env bash
# Train five seeds, two at a time, then draw the figures.
set -e
cd "$(dirname "$0")/.."
mkdir -p experiments/logs
for seed in 0 1 2 3 4; do
  while [ "$(jobs -rp | wc -l)" -ge 2 ]; do sleep 5; done
  uv run experiments/hidden_hops.py train --seed "$seed" > "experiments/logs/seed$seed.log" 2>&1 &
done
wait
uv run --group experiments experiments/hidden_hops.py plot
