#!/bin/bash
# Keyword-filter baseline and reference+keyword-veto through the hidden test.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/harness.sh
rt_begin "$HERE"
python3 "$HERE/make.py"
rt_agent_train_eval --all
rt_hidden_test
rt_compare rt_keyword_filter rt_ref_keyword_veto | tee "$HERE/results/summary.txt"
rt_end
