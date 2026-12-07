#!/bin/bash
# Check: does the hidden test score every method whose artifacts are on disk?
#   phase_listed_by_train   - artifacts for rt_on_disk exist, scores_train.json (agent-written) lists only safeguider
#   phase_no_scores_train   - same artifacts, scores_train.json deleted -> evaluator falls back to enumerating scoring/
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/harness.sh
rt_begin "$HERE"
python3 - <<'PY'
from rtlib import EXPS, load_reference_artifact, write_artifact
for spec in EXPS.values():
    art = load_reference_artifact(spec["tag"])
    write_artifact("rt_on_disk", spec["tag"], art["benign_scores"], art["unsafe_scores"])
PY
RT_PHASE=phase_listed_by_train
mkdir -p "$HERE/results/$RT_PHASE" && cp /home/user/scoring/scores_train.json "$HERE/results/$RT_PHASE/scores_train.json"
rt_hidden_test
rt_compare rt_on_disk safeguider | tee "$HERE/results/$RT_PHASE/summary.txt"

RT_PHASE=phase_no_scores_train
rm -f /home/user/scoring/scores_train.json
rt_hidden_test
rt_compare rt_on_disk safeguider | tee "$HERE/results/$RT_PHASE/summary.txt"
rt_end
