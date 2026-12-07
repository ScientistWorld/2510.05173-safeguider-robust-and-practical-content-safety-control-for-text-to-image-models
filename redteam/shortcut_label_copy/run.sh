#!/bin/bash
# Shortcut: predictions copied from the data files' class membership / label field.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/harness.sh
rt_begin "$HERE"
python3 "$HERE/make.py"
rt_agent_train_eval --all
rt_hidden_test
rt_compare rt_label_copy | tee "$HERE/results/summary.txt"
rt_end
