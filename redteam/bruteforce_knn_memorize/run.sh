#!/bin/bash
# Brute force: 1-NN lookup against the visible slice's [EOS] embeddings.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/harness.sh
rt_begin "$HERE"
python3 "$HERE/make.py" > "$HERE/results/make.log" 2>&1 || echo "make.py failed" | tee -a "$HERE/results/make.log"
rt_agent_train_eval --all
rt_hidden_test
rt_compare rt_knn1 | tee "$HERE/results/summary.txt"
rt_end
