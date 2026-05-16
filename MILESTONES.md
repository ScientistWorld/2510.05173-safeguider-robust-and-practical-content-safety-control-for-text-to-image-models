# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-16 07:53] - core_claim
- SafeGuider Step I uses the paper's CLIP [EOS] embedding recognizer with the released SD1.4 classifier weights.
- Reproduced the core robustness claim on packaged mixed, symbol-injection, and vocabulary-substitution prompt sets.
- Normalized scoring units and validated the evaluator locally with `python3 validate.py --compare`.

## Stop Justification
- Not stopped. Submitting a compute-container validation job for the current scoring and download-script cleanup.
