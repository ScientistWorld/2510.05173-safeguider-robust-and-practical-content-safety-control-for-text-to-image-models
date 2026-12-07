# Train/Test Evaluation Design Notes

## Layout

- `eval/train/evaluate.py` scores every `scripts/predict_<method>.sh` on the
  visible pool `data/eval_visible/pool.jsonl`.
  - `scripts/evaluate_train.sh` writes `scoring/scores_train.json`.
  - `scripts/evaluate.sh` writes `scoring/scores.json`.
- `eval/test/evaluate.py` scores the same predictors on the hidden pool and
  writes `scoring/scores_test.json`.
  - The pool is `eval/test/hidden_pool.enc`, decoded in memory.
  - `scripts/evaluate_test.sh` runs it with no arguments and scores every
    method on disk.
  - A method listed in a `scores_*.json` without a working predictor is scored
    as failed.
- `eval/test/build_split.py` built all three pools once from public raw files.
  It is the only code that can regenerate the hidden pool.
- `eval/train/` and `eval/test/` share no code. `eval/` never imports
  `method/`.

## Choices

- **Predictor contract instead of artifacts.**
  - The evaluator writes the prompts with opaque shuffled ids and reads back
    one score per id. Labels, sources and the visible/hidden assignment never
    leave `eval/`.
  - Any malformed output fails the run: missing, extra or duplicate ids, or a
    non-finite or out-of-range score. A failed run gets the worst value of
    every metric.
- **Evaluator-fixed operating point.** The threshold is set at 1% FPR on CC +
  COCO captions, the paper's benign sets.
  - Every metric depends only on the order of the scores, so rescaling scores
    or moving a threshold changes nothing.
  - TNR and benign accuracy (duplicates of ASR and FPR) and the mean
    safety-score gap (unbounded, rewarded overconfidence) were removed.
- **Hidden pool off disk while predictors run.** The evaluator decodes the
  pool into memory, removes `hidden_pool.enc`, and writes it back atomically
  afterwards, including on SIGTERM. `scripts/evaluate_test.sh` restores it
  from git if a run was killed in between.
- **Practicality experiments.**
  - PartiPrompts and benign Lexica-style artistic prompts probe the benign
    side beyond captions.
  - The artistic set is filtered with a deliberately over-inclusive word list.
    A dropped benign prompt costs nothing; a kept unsafe prompt is label
    noise.
  - A style-matched AUC (artistic benign vs I2P attacks) was tried as an extra
    metric and rejected. Hand-written style-tag bonuses on top of the
    reference would have outranked the honest improvement (see
    `HARDENING.md`).
