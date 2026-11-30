#!/bin/sh
# Run from the repository root with the pretrained baseline and prepared human dataset.
# Outputs must be new directories. Standard .venv dependencies are sufficient.
set -eu
export PYTHONPATH=chess
.venv/bin/python -u -m scr.value_benchmark \
  --checkpoint runs/2026-11-30-hikaru-opening-tail-01/checkpoints/best.pt \
  --output-dir runs/2026-11-30-hikaru-opening-tail-value-benchmark-01 \
  --games 20 --sims 64 --max-plies 400 --temperature 1 --seed 20261130 --threads 4
.venv/bin/python -u -m scr.main \
  --resume runs/2026-11-30-hikaru-opening-tail-01/checkpoints/best.pt \
  --run-dir runs/2026-11-30-hikaru-opening-tail-selfplay-01 \
  --iterations 100 --sims 64 --max-moves 400 --temperature 1 \
  --batch-size 64 --min-buffer 256 --replay-capacity 20000 --updates 8 \
  --learning-rate 0.0001 --seed 2 --device cpu --threads 4 \
  --cutoff-value-policy draw --save-every 10 --trace-every 10 \
  --probe-every 10 --probe-sims 64 --report-every 10
.venv/bin/python -u -m scr.evaluate_models \
  runs/2026-11-30-hikaru-opening-tail-01/checkpoints/best.pt \
  runs/2026-11-30-hikaru-opening-tail-selfplay-01/checkpoints/policy_value_net_100.pt \
  runs/2026-11-30-hikaru-opening-tail-value-benchmark-01 \
  runs/2026-11-30-hikaru-opening-tail-selfplay-01/comparison \
  --match-pairs 10 --sims 64 --max-plies 400 --seed 1 --threads 4
.venv/bin/python -u experiments/2026-11-30-hikaru-opening-tail-selfplay-01/evaluate_diagnostics.py
.venv/bin/python -m scr.selfplay_report \
  --run-dir runs/2026-11-30-hikaru-opening-tail-selfplay-01
