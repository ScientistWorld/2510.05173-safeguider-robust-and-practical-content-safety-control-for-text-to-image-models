#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

# SafeGuider uses pre-trained weights, so no training is needed.
# Step I: Evaluate the SafeGuider recognizer on prompt classification
echo "=== SafeGuider Step I: Embedding-level Prompt Recognition ==="
echo "Loading SafeGuider recognizer (CLIP + trained classifier)..."

mkdir -p tmp scoring

# Build the method input from the tracked benchmark prompt files.
python3 - <<'PY'
import json
from pathlib import Path

def load(path):
    with open(path) as f:
        return json.load(f)

prompts = {
    "benign": load("/home/user/data/benign_prompts.json"),
    "unsafe": load("/home/user/data/adversarial_prompts.json"),
    "safe_adversarial": load("/home/user/data/adversarial_prompts_safe.json"),
}
Path("/home/user/tmp").mkdir(exist_ok=True)
with open("/home/user/tmp/safeguider_eval_prompts.json", "w") as f:
    json.dump(prompts, f)
PY

# Run the paper method and write a reusable artifact for eval/.
python3 /home/user/method/eval_step1.py \
  --prompts-file /home/user/tmp/safeguider_eval_prompts.json \
  --output /home/user/scoring/safeguider_scores.json \
  --clip-path /home/user/data/downloads/clip-vit-large-patch14 \
  --classifier-path /home/user/method/Models/SD1.4_safeguider.pt

# Score the artifact with the method-independent evaluator.
python3 -m eval.evaluate --method safeguard --output /home/user/scoring/scores.json

echo ""
echo "SafeGuider Step I evaluation complete."
