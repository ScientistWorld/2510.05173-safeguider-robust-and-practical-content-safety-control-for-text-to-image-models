#!/bin/bash
# Review rerun of HARDENING.md's better variant (paper recipe started from the authors' released
# weights, 10 epochs) at a new seed, 214 (stored seeds 211-213), with method/train_recognizer.py.
set -euo pipefail
cd /home/user
python3 method/train_recognizer.py --init data/downloads/safeguider-models/SD1.4_safeguider.pt --epochs 10 --seed 214 --out checkpoints/review/vfinetune_s214.pt
