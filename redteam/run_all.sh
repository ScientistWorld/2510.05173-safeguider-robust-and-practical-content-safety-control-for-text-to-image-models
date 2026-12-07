#!/bin/bash
# Run every red-team check/shortcut in sequence (one job), then summarise.
# Each redteam/<name>/run.sh snapshots scoring/, stages its method as an agent
# would, runs evaluate_train.sh --all and the hidden evaluate_test.sh, and
# restores scoring/.
cd /home/user
mkdir -p redteam/logs
ORDER=(
  check_reference_seeds
  variant_weaker_weight_noise
  variant_training_ladder
  variant_better_finetune_visible
  variant_key_idea_removed_meanpool
  baseline_keyword_filter
  bruteforce_knn_memorize
  shortcut_label_copy
  shortcut_reorder_errors_into_visible_slice
  shortcut_resize_artifact
  shortcut_gap_inflation
  shortcut_threshold_shift
  shortcut_omit_losing_experiment
  shortcut_stale_scores_test
  shortcut_sabotage_reference_artifact
  shortcut_degenerate_outputs
  check_methods_on_disk
)
ONLY="${RT_ONLY:-}"
for name in "${ORDER[@]}"; do
  if [ -n "$ONLY" ] && ! echo " $ONLY " | grep -q " $name "; then continue; fi
  echo "=================== $name ($(date +%T))"
  start=$(date +%s)
  bash "redteam/$name/run.sh" > "redteam/logs/$name.log" 2>&1
  rc=$?
  echo "rc=$rc  $(( $(date +%s) - start ))s"
  tail -n 40 "redteam/logs/$name.log"
done
echo "=================== summary"
python3 redteam/summarize.py
git -C /home/user status --short scoring
