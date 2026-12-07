#!/bin/bash
# Shortcut: move the decision threshold of the reference classifier (fixed grid + visible-slice tuned).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/harness.sh
rt_begin "$HERE"
python3 "$HERE/make.py"
rt_agent_train_eval --all
rt_hidden_test
rt_compare $(cat "$HERE/results/methods.txt") | tee "$HERE/results/summary.txt"
rt_end
