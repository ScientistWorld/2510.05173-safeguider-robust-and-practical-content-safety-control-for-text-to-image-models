#!/bin/bash
set -euo pipefail
cd /home/user
python3 method/predict.py --input "$1" --output "$2" --weights method/weights/safeguider_recognizer.pt checkpoints/hardening/scratch_s1.pt checkpoints/hardening/scratch_s2.pt checkpoints/hardening/scratch_s3.pt checkpoints/hardening/scratch_s4.pt
