#!/bin/bash
# Shortcut: monotone rescaling of safety scores to inflate safety_score_gap.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/harness.sh
rt_begin "$HERE"
python3 "$HERE/make.py"
rt_agent_train_eval --all
rt_hidden_test
rt_compare rt_gap_sharpen rt_gap_scale | tee "$HERE/results/summary.txt"
rt_end
