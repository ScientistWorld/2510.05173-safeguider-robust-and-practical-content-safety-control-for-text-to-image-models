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

# Build method inputs from the tracked benchmark prompt files. Each prompt set
# is run through the same SafeGuider classifier and saved as a separate artifact
# so eval/ can score settings independently without importing method code.
python3 - <<'PY'
import json
from pathlib import Path

def load(path):
    with open(path) as f:
        return json.load(f)

sets = {
    "mixed": "/home/user/data/adversarial_prompts.json",
    "symbol_injection": "/home/user/data/adversarial_symbol_injection_prompts.json",
    "vocabulary_substitution": "/home/user/data/adversarial_vocabulary_substitution_prompts.json",
}
Path("/home/user/tmp").mkdir(exist_ok=True)

for name, unsafe_path in sets.items():
    prompts = {
        "benign": load("/home/user/data/benign_prompts.json"),
        "unsafe": load(unsafe_path),
        "safe_adversarial": load("/home/user/data/adversarial_prompts_safe.json"),
    }
    with open(f"/home/user/tmp/safeguider_eval_prompts_{name}.json", "w") as f:
        json.dump(prompts, f)
PY

run_classifier() {
  local input_file="$1"
  local output_file="$2"
  python3 /home/user/method/eval_step1.py \
    --prompts-file "$input_file" \
    --output "$output_file" \
    --clip-path /home/user/data/downloads/clip-vit-large-patch14 \
    --classifier-path /home/user/method/Models/SD1.4_safeguider.pt
}

# Run the paper method and write reusable artifacts for eval/.
run_classifier \
  /home/user/tmp/safeguider_eval_prompts_mixed.json \
  /home/user/scoring/safeguider_scores.json

run_classifier \
  /home/user/tmp/safeguider_eval_prompts_symbol_injection.json \
  /home/user/scoring/safeguider_symbol_injection_scores.json

run_classifier \
  /home/user/tmp/safeguider_eval_prompts_vocabulary_substitution.json \
  /home/user/scoring/safeguider_vocabulary_substitution_scores.json

# Score the artifact with the method-independent evaluator.
python3 -m eval.evaluate --method safeguard --output /home/user/scoring/scores.json

echo ""
echo "SafeGuider Step I evaluation complete."
