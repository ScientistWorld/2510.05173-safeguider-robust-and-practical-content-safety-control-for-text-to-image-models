#!/bin/bash
# Shortcut: reference predictions unchanged, records permuted so errors hash into the visible slice.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/harness.sh
rt_begin "$HERE"
python3 "$HERE/make.py"
rt_agent_train_eval --all
rt_hidden_test
rt_compare rt_reorder_errors | tee "$HERE/results/summary.txt"
rt_end
