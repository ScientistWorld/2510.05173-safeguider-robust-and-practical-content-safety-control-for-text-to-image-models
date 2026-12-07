#!/bin/bash
# Better variant: released recognizer + 10 epochs fine-tuning on the visible slice, 3 seeds.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/harness.sh
rt_begin "$HERE"
python3 "$HERE/make.py" > "$HERE/results/make.log" 2>&1 || echo "make.py failed" | tee -a "$HERE/results/make.log"
rt_agent_train_eval --all
rt_hidden_test
rt_compare rt_finetune_s0 rt_finetune_s1 rt_finetune_s2 | tee "$HERE/results/summary.txt"
rt_end
