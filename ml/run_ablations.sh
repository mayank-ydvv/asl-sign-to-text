#!/usr/bin/env bash
# Phase 4 ablations: each setting with seeds 42 and 43 (main seed 42 is already in results.md).
# Usage: bash ml/run_ablations.sh   (from the repo root; ~20 min on an M4)
set -euo pipefail
PY=.venv/bin/python
mkdir -p ml/reports ml/checkpoints
run() { local tag=$1 seed=$2; shift 2
  $PY ml/train.py --tag "$tag" --seed "$seed" --out "ml/checkpoints/${tag}_s${seed}.pt" "$@" \
    > "ml/reports/train_${tag}_s${seed}.log" 2>&1
  tail -1 "ml/reports/train_${tag}_s${seed}.log"; }
run main 43
for seed in 42 43; do
  run no-velocity "$seed" --no-velocity
  run no-mirror "$seed" --no-mirror
  run hidden-128 "$seed" --hidden 128
  run hidden-256 "$seed" --hidden 256
done
