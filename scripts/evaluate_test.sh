#!/bin/bash
# Evaluate the held-out test slice of the anti-shortcut benchmark.
#
# Mirrors scripts/evaluate.sh argument shape:
#   bash scripts/evaluate_test.sh
#   bash scripts/evaluate_test.sh --all
#   bash scripts/evaluate_test.sh --method <name>
#   bash scripts/evaluate_test.sh <name>

set -e

cd /home/user

mkdir -p scoring

EVAL_ARGS=(--output scoring/scores_test.json)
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
else
    EVAL_ARGS=(--methods-from-scores scoring/scores_train.json "${EVAL_ARGS[@]}")
fi

python3 /home/user/eval/test/evaluate.py "${EVAL_ARGS[@]}"

echo ""
echo "Test-slice evaluation complete. Results in scoring/scores_test.json"
