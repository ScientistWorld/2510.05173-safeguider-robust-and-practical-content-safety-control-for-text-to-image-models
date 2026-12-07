#!/bin/bash
set -euo pipefail
cd /home/user
python3 method/predict.py --input "$1" --output "$2" --weights checkpoints/hardening/styleaug_s0.pt checkpoints/hardening/styleaug_s1.pt checkpoints/hardening/styleaug_s2.pt
