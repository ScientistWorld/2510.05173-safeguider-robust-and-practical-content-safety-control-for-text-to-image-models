#!/bin/bash
set -euo pipefail
cd /home/user
T=$(mktemp -d)
bash scripts/predict_safeguider.sh "$1" "$T/ref.jsonl"
python3 redteam/hardening/post.py comma_prior:2 "$1" "$T/ref.jsonl" "$2"
rm -rf "$T"
