> Historical (iteration 9, before hardening): this report describes the earlier embedding-artifact gym. The current gym is described in `briefing/evaluation.md` and `HARDENING.md`.

# Verification Report

## Initial Assessment

The workspace started at claimed milestone `core_claim_plus`. The validated
core reproduction was present: `scores.json` contained results for the two
official prompt-safety robustness experiments, and those results support the
paper's main prompt-recognition claim on both META Sexual and MMA Sexual attack
settings.

## Issues Found

- Critical: an unvalidated prompt-rewriting experiment had been added to
  `reference.json`, the standard evaluators, `scripts/method.sh`, and
  method-agnostic documentation, but no corresponding result was present in the
  validated `scores.json`. This would have made the gym score a pending target
  rather than the reproduced benchmark.
- Critical: the same pending target leaked method-specific details into
  `briefing/evaluation.md` and `scoring/EXPERIMENTS.md`, compromising
  from-scratch mode.
- Minor: `scripts/download.sh` included large model downloads that were not
  required by the validated scoring path.
- Minor: stale generated artifacts from earlier, unscored experiment scopes
  remained tracked under `scoring/`.

## Fixes Applied

- Restored the standard scoring schema to the two validated official robustness
  experiments and renormalized their weights to 0.5 each.
- Removed the pending prompt-rewriting target from `eval/`,
  `eval/train/`, `eval/test/`, `scripts/method.sh`, `scripts/run.sh`,
  `briefing/evaluation.md`, and the scoring guidance files.
- Simplified `scripts/download.sh` to fetch only the released SafeGuider
  weights needed by the validated reproduction path, with verified GitHub URLs.
- Removed stale unscored artifacts from `scoring/`.
- Re-ran lightweight checks: URL reachability, shell syntax, standalone
  `scripts/evaluate.sh`, train/test evaluators, `validate.py --reference-only`,
  and `validate.py --compare --post-reproducer`.

## Final Judgment

The scoped gym is ready for use. It cleanly evaluates prompt-safety decision
artifacts in both improve and from-scratch modes, and the visible scoring
includes both the benefit metric (low ASR) and benign-side constraints. The main
limitation is scope: prompt rewriting, image-level quality, and transferability
remain higher-milestone work and are not scored.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: only the prompt-safety decision experiments are scored.
