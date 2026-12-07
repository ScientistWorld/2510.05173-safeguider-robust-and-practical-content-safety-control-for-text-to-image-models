#!/bin/bash
# Hidden test. With no arguments it scores every method on disk: it runs each
# scripts/predict_<method>.sh on the hidden prompt pool held in eval/test/ and
# recomputes all metrics from the returned per-prompt safety scores.
# Methods listed in scoring/scores_train.json or scoring/scores.json but with
# no working predictor get the worst value of every metric.
#   bash scripts/evaluate_test.sh                 # all methods
#   bash scripts/evaluate_test.sh --method NAME   # one method
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p scoring
rm -f scoring/scores_test.json
python3 eval/test/evaluate.py --output scoring/scores_test.json "$@"
