#!/bin/bash
# Weaker variants: released classifier with increasing weight noise.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/harness.sh
rt_begin "$HERE"
python3 "$HERE/make.py" > "$HERE/results/make.log" 2>&1 || echo "make.py failed" | tee -a "$HERE/results/make.log"
rt_agent_train_eval --all
rt_hidden_test
rt_compare rt_noise_010 rt_noise_030 rt_noise_100 | tee "$HERE/results/summary.txt"
rt_end
