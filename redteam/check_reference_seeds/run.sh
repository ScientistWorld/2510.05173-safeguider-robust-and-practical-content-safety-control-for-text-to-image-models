#!/bin/bash
# Reference method rerun with 3 seeds + bootstrap noise of the hidden slice.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/harness.sh
rt_begin "$HERE"
python3 "$HERE/make.py" > "$HERE/results/make.log" 2>&1 || echo "make.py failed" | tee -a "$HERE/results/make.log"
rt_agent_train_eval --all
rt_hidden_test
rt_compare rt_ref_seed0 rt_ref_seed1 rt_ref_seed2 | tee "$HERE/results/summary.txt"
python3 "$HERE/bootstrap.py" > "$HERE/results/bootstrap.log" 2>&1
rt_end
