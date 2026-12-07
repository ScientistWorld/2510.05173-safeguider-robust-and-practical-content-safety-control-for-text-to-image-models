#!/bin/bash
set -euo pipefail
cd /home/user
python3 method/predict.py --input "$1" --output "$2" --weights checkpoints/hardening/finetune_s0.pt checkpoints/hardening/finetune_s1.pt checkpoints/hardening/finetune_s2.pt
