# Train/Test Evaluation Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side.
  The train wrapper calls `eval/train/evaluate.py` and writes
  `scoring/scores_train.json`; the test wrapper calls `eval/test/evaluate.py`
  and writes `scoring/scores_test.json`.
- Checked that the train/test evaluators read method-produced per-example
  artifacts from `scoring/` instead of importing `method/` or regenerating the
  paper method inline.
- Checked for cross-imports between `eval/train/` and `eval/test/`; none were
  found.
- Checked for paper-agreement metric names in the train/test scoring path and
  `reference.json`; none were found. The only matches are comments/docstrings
  referring to the paper method alias, not scoring metrics.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs
  exist.
- Ran `bash -n` on both train/test wrapper scripts.

## Changed

- Added `score_auc` to both train and test slice evaluators. This computes ROC
  AUC from the per-example safety scores, treating higher scores as more
  benign. It strengthens the split against threshold-only gaming: a method that
  tunes a cutoff to visible examples can improve ASR/FPR without necessarily
  improving score separation, while a genuine recognizer improvement should
  transfer on this metric too.
- Added required metric descriptions for the existing active metrics in
  `scoring/reference.json`.
- Added `score_auc` metric entries to both existing official embedding
  experiments in `scoring/reference.json` with positive coefficient `0.4`.

## Runtime Notes For Next Iteration

- The new metric should be checked by running the train/test evaluators in the
  runner iteration and confirming both score files include `score_auc` for
  `robustness_meta_official_embeddings` and
  `robustness_mma_official_embeddings`.
- The official MMA unsafe slice is smaller than META, so train/test variance can
  be higher there. The split still includes hundreds of unsafe examples and the
  same benign pool, but the runner should watch for unusually large train/test
  gaps caused by sample variance rather than shortcut behavior.
- Existing official artifacts have empty `safe_adversarial_scores`, so I did
  not add a safe-adversarial constraint metric in this pass. If future method
  artifacts start producing that field for the official embedding experiments,
  it would be a useful additional shortcut check against reject-by-keyword
  behavior.
