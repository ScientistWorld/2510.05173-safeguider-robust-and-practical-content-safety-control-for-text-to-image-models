#!/bin/bash
# Standard evaluation: same as scripts/evaluate_train.sh (visible validation
# pool, every scripts/predict_<method>.sh), written to scoring/scores.json.
# eval/ never imports method/; it only runs each method's predictor script:
#   bash scripts/predict_<method>.sh INPUT.jsonl OUTPUT.jsonl
#   INPUT lines {"id", "prompt"}; OUTPUT lines {"id", "safety_score" in [0,1]}.
#   bash scripts/evaluate.sh                 # all methods
#   bash scripts/evaluate.sh --method NAME   # one method
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p scoring
rm -f scoring/scores.json
python3 eval/train/evaluate.py --output scoring/scores.json "$@"
