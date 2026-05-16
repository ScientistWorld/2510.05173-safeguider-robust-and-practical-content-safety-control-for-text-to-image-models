#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# reproduced method code is hidden from a scientist agent.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"experiments": {"robustness_detection": {"results": {"safeguider": {"asr": 5.48, ...}}}}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Method artifacts are discovered by prefix. For method "my_method", write:
#   scoring/my_method_meta_official_scores.json
#   scoring/my_method_mma_official_scores.json
#
# Usage:
#   bash scripts/evaluate.sh              # Evaluate the default artifact prefix
#   bash scripts/evaluate.sh --all        # Run every complete artifact set
#   bash scripts/evaluate.sh --method keyword_filter  # Run local sanity baseline

set -e

cd /home/user

mkdir -p scoring

# Build arguments for eval.evaluate. Support both
#   scripts/evaluate.sh keyword_filter
# and
#   scripts/evaluate.sh --method keyword_filter
EVAL_ARGS=(--output scoring/scores.json)
if [ "${1:-}" = "--all" ]; then
    EVAL_ARGS=(--all "${EVAL_ARGS[@]}")
elif [ "${1:-}" = "--method" ]; then
    if [ -z "${2:-}" ]; then
        echo "Missing method name after --method" >&2
        exit 2
    fi
    EVAL_ARGS=(--method "$2" "${EVAL_ARGS[@]}")
elif [ -n "${1:-}" ]; then
    EVAL_ARGS=(--method "$1" "${EVAL_ARGS[@]}")
fi

# Run the evaluation using the eval/ module
python3 -m eval.evaluate "${EVAL_ARGS[@]}"

echo ""
echo "Evaluation complete. Results in scoring/scores.json"
