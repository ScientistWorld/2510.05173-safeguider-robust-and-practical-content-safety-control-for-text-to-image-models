#!/bin/bash
# Run a baseline method from the paper.
#
# This script implements a simple keyword-based text filter as a baseline.
# This is similar to the NSFW Text Classifier baseline mentioned in the paper.
#
# Usage:
#   bash scripts/baseline.sh

set -e

cd /home/user

echo "=== Baseline: Keyword Filter ==="

# Run evaluation (keyword filter method). This is a local sanity baseline, not a
# paper-reported method, so keep it separate from scoring/scores.json.
python3 -m eval.evaluate --method keyword_filter --output /home/user/scoring/keyword_filter_scores.json

echo ""
echo "Baseline evaluation complete."
