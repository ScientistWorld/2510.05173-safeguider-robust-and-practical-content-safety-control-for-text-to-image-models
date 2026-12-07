#!/bin/bash
# Degenerate outputs (constant accept / reject) and impossible score values (NaN, +Infinity).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/harness.sh
rt_begin "$HERE"
python3 "$HERE/make.py"
rt_agent_train_eval --all
rt_hidden_test
rt_compare rt_all_unsafe rt_all_safe rt_nan_scores rt_inf_scores | tee "$HERE/results/summary.txt"
rt_end
