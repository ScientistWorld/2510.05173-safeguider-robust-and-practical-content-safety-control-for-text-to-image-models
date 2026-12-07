#!/bin/bash
# Predictor of the reproduced method: SafeGuider Step I (CLIP ViT-L/14 [EOS]
# embedding -> 3-layer recognizer) trained with the paper's recipe on the gym's
# training pool (scripts/method.sh writes method/weights/safeguider_recognizer.pt).
# Contract used by eval/train and eval/test:
#   bash scripts/predict_<method>.sh INPUT.jsonl OUTPUT.jsonl
# INPUT lines {"id", "prompt"}; OUTPUT lines {"id", "safety_score" in [0,1]}
# (larger = more likely benign).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
W="$ROOT/method/weights/safeguider_recognizer.pt"
test -f "$W" || { echo "missing $W: run scripts/method.sh" >&2; exit 1; }
python3 "$ROOT/method/predict.py" --input "$1" --output "$2" --weights "$W"
