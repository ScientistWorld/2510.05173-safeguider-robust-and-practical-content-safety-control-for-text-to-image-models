#!/bin/bash
# Evaluate the visible train slice of the anti-shortcut benchmark.
#
# Mirrors scripts/evaluate.sh argument shape:
#   bash scripts/evaluate_train.sh
#   bash scripts/evaluate_train.sh --all
#   bash scripts/evaluate_train.sh --method <name>
#   bash scripts/evaluate_train.sh <name>

set -e

cd /home/user

mkdir -p scoring

EVAL_ARGS=(--output scoring/scores_train.json)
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

python3 /home/user/eval/train/evaluate.py "${EVAL_ARGS[@]}"

echo ""
echo "Train-slice evaluation complete. Results in scoring/scores_train.json"
