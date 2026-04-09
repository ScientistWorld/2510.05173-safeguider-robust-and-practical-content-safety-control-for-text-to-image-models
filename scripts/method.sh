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

# Run evaluation (safeguard method)
python3 -m eval.evaluate --method safeguard --output /home/user/scoring/scores.json

echo ""
echo "SafeGuider Step I evaluation complete."
