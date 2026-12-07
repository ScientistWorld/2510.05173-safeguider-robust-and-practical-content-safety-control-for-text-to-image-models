#!/bin/bash
set -euo pipefail
cd /home/user
python3 method/predict.py --input "$1" --output "$2" --weights data/downloads/safeguider-models/SD1.4_safeguider.pt checkpoints/hardening/finetune_s0.pt
