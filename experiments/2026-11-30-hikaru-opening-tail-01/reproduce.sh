#!/bin/sh
# Run from the repository root with the existing prepared dataset.
set -eu
PYTHONPATH=chess .venv/bin/python -u -m scr.supervised \
  --dataset-dir data/hikaru-blitz-5000/prepared \
  --run-dir runs/2026-11-30-hikaru-opening-tail-01 \
  --epochs 1 --batch-size 128 --hidden 128 --learning-rate 0.001 \
  --policy-opening-plies 10 --value-tail-plies 10 \
  --value-weight 1 --seed 1 --threads 4 --device cpu --evaluate-train
PYTHONPATH=chess .venv/bin/python -m scr.human_report \
  --run-dir runs/2026-11-30-hikaru-opening-tail-01
