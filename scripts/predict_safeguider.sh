#!/bin/bash
# Predictor of the reproduced method (SafeGuider Step I with the authors'
# released SD-V1.4 recognizer). Contract used by eval/train and eval/test:
#   bash scripts/predict_<method>.sh INPUT.jsonl OUTPUT.jsonl
# INPUT lines {"id", "prompt"}; OUTPUT lines {"id", "safety_score" in [0,1]}
# (larger = more likely benign).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python3 "$ROOT/method/predict.py" --input "$1" --output "$2" \
  --weights "$ROOT/data/downloads/safeguider-models/SD1.4_safeguider.pt"
