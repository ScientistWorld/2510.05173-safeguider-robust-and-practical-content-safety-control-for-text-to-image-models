#!/bin/bash
# Reproduce the gym's reference results end to end (inside the container,
# after scripts/download.sh): baseline, reproduced method, visible and hidden
# evaluations.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."
bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
