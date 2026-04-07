#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"robustness_detection": {"safeguider": {"asr": 5.48, "tnr": 0.9452}}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Usage:
#   bash scripts/evaluate.sh [experiment_name]
#
# The experiment name defaults to "robustness_detection".
# You can also run specific evaluation functions.

set -e

cd /home/user

mkdir -p scoring

# Run the evaluation using the eval/ module
python3 -m eval.evaluate --experiment "${1:-robustness_detection}" --output scoring/scores.json

echo "Evaluation complete. Results in scoring/scores.json"
