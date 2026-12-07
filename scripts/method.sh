#!/bin/bash
# Reproduce the paper's method (SafeGuider Step I) end to end:
#   1. train the embedding-level recognizer with the paper's recipe (Sec. 5.2):
#      CLIP ViT-L/14 [EOS] embeddings, 768-1024-512-2 MLP, class-balanced loss
#      (Eq. 4), SGD lr 1e-3 momentum 0.9, batch 32, 50 epochs, seed 111, on the
#      visible training pool data/train_pool/train.jsonl;
#   2. score it on the visible validation pool (scoring/scores.json).
# The trained weights (method/weights/safeguider_recognizer.pt) are what
# scripts/predict_safeguider.sh serves to the evaluators. Set RETRAIN=0 to
# keep existing weights.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."
W=method/weights/safeguider_recognizer.pt
if [ "${RETRAIN:-1}" = "1" ] || [ ! -f "$W" ]; then
    python3 method/train_recognizer.py --out "$W" --seed 111 --epochs 50
fi
bash scripts/evaluate.sh --method safeguider
