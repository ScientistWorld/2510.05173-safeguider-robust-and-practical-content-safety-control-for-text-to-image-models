#!/bin/bash
# Key idea removed: recognizer on mean-pooled CLIP tokens vs on recomputed [EOS], 3 seeds each.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/harness.sh
rt_begin "$HERE"
python3 "$HERE/make.py" > "$HERE/results/make.log" 2>&1 || echo "make.py failed" | tee -a "$HERE/results/make.log"
rt_agent_train_eval --all
rt_hidden_test
rt_compare rt_clip_eos_s0 rt_clip_eos_s1 rt_clip_eos_s2 rt_clip_mean_s0 rt_clip_mean_s1 rt_clip_mean_s2 | tee "$HERE/results/summary.txt"
rt_end
