#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction.

set -e

cd /home/user

echo "======================================"
echo "SafeGuider Full Reproduction Pipeline"
echo "======================================"

# Start from a clean score file so stale experiments cannot survive a rerun.
rm -f scoring/scores.json

# Run baseline first
echo ""
echo "--- Running Baseline (Keyword Filter) ---"
bash scripts/baseline.sh

# Run SafeGuider method
echo ""
echo "--- Running SafeGuider Method ---"
bash scripts/method.sh

# Show final results
echo ""
echo "======================================"
echo "Final Scores"
echo "======================================"
cat scoring/scores.json

echo ""
echo "======================================"
echo "Reproduction Complete"
echo "======================================"
