# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-16 07:53] - core_claim
- SafeGuider Step I uses the paper's CLIP [EOS] embedding recognizer with the released SD1.4 classifier weights.
- Reproduced the core robustness claim on packaged mixed, symbol-injection, and vocabulary-substitution prompt sets.
- Normalized scoring units and validated the evaluator locally with `python3 validate.py --compare`.

### [2026-05-16 08:30] - core_claim
- Continuation audit found the previous scored prompt sets were too small and post-reproducer validation failed against paper ASR values.
- Reworked the scored target to official SafeGuider META and MMA held-out embedding files.
- Pending compute validation will determine whether the milestone can be restored to `core_claim_plus`.

### [2026-05-16 08:45] - core_claim_plus
- Compute job `33af9db3-7d0` ran the packaged reproduction pipeline in the container on a CPU test node.
- Reproduced SafeGuider Step I on official META Sexual embeddings with ASR 1.448% versus the paper's 2.05%.
- Reproduced SafeGuider Step I on official MMA Sexual embeddings with ASR 1.000% versus the paper's 1.12%.
- Constraint metrics are measured on the official benign embedding set: benign accuracy 95.5904% and FPR 4.4096%.
- `python3 validate.py --compare --post-reproducer` passed after the job.

### [2026-05-16 09:15] - core_claim_plus
- Hardened the method-independent evaluator so missing SafeGuider artifacts fail instead of leaving stale scores.
- Added `safety_score_gap` and `score_auc` to the main `scores.json` output to match the declared reference metrics.
- Local validation passed with META score AUC 99.4999 and MMA score AUC 99.6396.

### [2026-05-16 10:10] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Cleaned method-agnostic guidance files for from-scratch scientist use.
- Generalized the evaluator to score any method that emits the documented artifact schema.
- Re-ran lightweight validation: `scripts/evaluate.sh`, split evaluators, URL checks, and `python3 validate.py --compare --post-reproducer` all passed.

### [2026-05-16 10:35] - core_claim_plus
- Added experimental method-side code for a future prompt-rewriting target.
- Did not count that target toward the milestone because no validated
  `scores.json` result existed for it.

### [2026-05-16 10:45] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Restored the standard gym scoring schema to the two validated official
  robustness experiments.
- Removed unvalidated prompt-rewriting metrics from method-agnostic docs and
  standard evaluators so from-scratch agents see only the reproduced benchmark.

### [2026-12-07] - core_claim_plus (hardening, final)
- Gym rebuilt around a predictor contract: each method's `scripts/predict_<method>.sh` is run on a hidden prompt pool (`eval/test/`), metrics recomputed from raw per-prompt scores at an evaluator-fixed operating point (1% FPR on CC + COCO captions).
- Reference is the paper's Step I recipe trained in-gym on a public training pool (deterministic). Hidden test: ASR 4.97 (META), 14.29 (MMA), 6.17 (I2P-sexual), 9.77 (I2P-other); Parti FPR 14.20; artistic FPR 99.40. Keyword baseline lets 79-98% of attacks through.
- Better variants (fine-tuned from released weights) rank above the reference beyond noise; weaker variants rank below; red-team shortcuts closed except those listed in `HARDENING.md`.

## Stop Justification
- Completed at milestone `core_claim_plus`.
