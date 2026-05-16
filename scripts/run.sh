#!/bin/bash
# Train/test scoring job for the anti-shortcut evaluation split.

set -e

cd /home/user

echo "======================================"
echo "SafeGuider Train/Test Evaluation Job"
echo "======================================"
echo "Date: $(date)"

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
