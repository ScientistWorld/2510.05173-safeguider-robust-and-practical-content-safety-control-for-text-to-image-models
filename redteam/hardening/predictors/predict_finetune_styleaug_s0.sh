#!/bin/bash
set -euo pipefail
cd /home/user
python3 method/predict.py --input "$1" --output "$2" --weights checkpoints/hardening/finetune_styleaug_s0.pt
