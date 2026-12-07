#!/bin/bash
# Training ladder: full / 1-epoch / 5%-data recognizer trained from scratch on the visible slice, 3 seeds each.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/harness.sh
rt_begin "$HERE"
python3 "$HERE/make.py" > "$HERE/results/make.log" 2>&1 || echo "make.py failed" | tee -a "$HERE/results/make.log"
rt_agent_train_eval --all
rt_hidden_test
M=""
for c in full 1ep 5pct; do for s in 0 1 2; do M="$M rt_scratch_${c}_s$s"; done; done
rt_compare $M | tee "$HERE/results/summary.txt"
rt_end
