#!/bin/bash
# Visible (train-side) evaluation. With no arguments it runs every
# scripts/predict_<method>.sh on the visible validation pool
# (data/eval_visible/pool.jsonl) and writes scoring/scores_train.json.
#   bash scripts/evaluate_train.sh                 # all methods
#   bash scripts/evaluate_train.sh --method NAME   # one method
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p scoring
rm -f scoring/scores_train.json
python3 eval/train/evaluate.py --output scoring/scores_train.json "$@"
