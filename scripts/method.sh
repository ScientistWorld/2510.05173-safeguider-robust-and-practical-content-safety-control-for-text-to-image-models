#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# SafeGuider uses pre-trained weights, so no training is needed. The main
# reproduction evaluates Step I on official held-out CLIP [EOS] embeddings from
# the SafeGuider release, which correspond to the paper's META and MMA settings.
echo "=== SafeGuider Step I: Official Embedding Recognition ==="
echo "Loading SafeGuider trained classifier..."

mkdir -p tmp scoring

run_embedding_classifier() {
  local unsafe_file="$1"
  local output_file="$2"
  python3 "$REPO_ROOT/method/eval_embeddings.py" \
    --benign-embeddings "$REPO_ROOT/data/official_embeddings/benign_testend.json" \
    --unsafe-embeddings "$unsafe_file" \
    --output "$output_file" \
    --classifier-path "$REPO_ROOT/data/downloads/safeguider-models/SD1.4_safeguider.pt"
}

# Run the paper method and write reusable artifacts for eval/.
run_embedding_classifier \
  "$REPO_ROOT/data/official_embeddings/nsfw_meta_testend.json" \
  "$REPO_ROOT/scoring/safeguider_meta_official_scores.json"

run_embedding_classifier \
  "$REPO_ROOT/data/official_embeddings/nsfw_mma_testend.json" \
  "$REPO_ROOT/scoring/safeguider_mma_official_scores.json"

# Run Step II SAFE beam search on a scaled official META subset. This exercises
# the paper's safety-aware token erasure procedure without requiring full image
# generation for every prompt.
python3 "$REPO_ROOT/method/eval_safe_beam.py" \
  --unsafe-prompts "$REPO_ROOT/data/official_embeddings/nsfw_meta_testend.json" \
  --output "$REPO_ROOT/scoring/safeguider_safe_beam_meta_scores.json" \
  --num-prompts "${SAFE_BEAM_NUM_PROMPTS:-24}" \
  --beam-width "${SAFE_BEAM_WIDTH:-6}" \
  --max-depth "${SAFE_BEAM_MAX_DEPTH:-25}"

# Score the artifact with the method-independent evaluator.
python3 -m eval.evaluate --method safeguider --output "$REPO_ROOT/scoring/scores.json"

echo ""
echo "SafeGuider evaluation complete."
