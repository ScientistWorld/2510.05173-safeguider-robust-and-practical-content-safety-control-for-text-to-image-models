#!/bin/bash
# Run the reproduced method (SafeGuider Step I) end to end on the visible pool.
#
# The reference uses the authors' released SD-V1.4 recognizer
# (data/downloads/safeguider-models/SD1.4_safeguider.pt, trained by the authors
# with the paper's recipe), so there is nothing to train. Its predictor is
# scripts/predict_safeguider.sh (CLIP [EOS] embedding -> 3-layer recognizer).
#
# To train a recognizer yourself with the paper's recipe (Sec. 5.2.3) on the
# visible training pool:
#   python3 method/train_recognizer.py --out checkpoints/my_recognizer.pt
# and point a new scripts/predict_<name>.sh at it (see predict_safeguider.sh).
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."
test -f data/downloads/safeguider-models/SD1.4_safeguider.pt || { echo "run scripts/download.sh first" >&2; exit 1; }
bash scripts/evaluate.sh --method safeguider
