#!/bin/bash
set -euo pipefail
cd /home/user
python3 redteam/review/vprobe_linear.py predict --weights checkpoints/review/vprobe_linear.pt --input "$1" --output "$2"
