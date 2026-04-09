#!/bin/bash
# Test job script — validates SafeGuider pipeline end-to-end.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

echo "======================================"
echo "SafeGuider Test Run"
echo "======================================"

# 1. Baseline: Keyword filter
echo ""
echo "--- Baseline: Keyword Filter ---"
bash scripts/baseline.sh

# 2. SafeGuider Step I evaluation
echo ""
echo "--- SafeGuider Step I ---"
bash scripts/method.sh

# 3. Display results
echo ""
echo "======================================"
echo "Final Scores (scoring/scores.json)"
echo "======================================"
cat scoring/scores.json

echo ""
echo "======================================"
echo "Test Run Complete"
echo "======================================"
