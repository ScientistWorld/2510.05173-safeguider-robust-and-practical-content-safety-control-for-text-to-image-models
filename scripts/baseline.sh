#!/bin/bash
# Simple baseline: a keyword blocklist (baseline/predict_keyword_filter.sh),
# scored on the visible validation pool. Kept out of scripts/ so the default
# evaluations only score submitted methods.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python3 eval/train/evaluate.py --predictors-dir baseline --output scoring/baseline_scores_train.json
