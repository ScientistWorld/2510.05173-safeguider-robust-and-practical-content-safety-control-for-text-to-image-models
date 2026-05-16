# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-16 00:00] - none
- Existing workspace inspected and paper source identified as SafeGuider.
- Confirmed the reproduction targets robust detection of adversarial text-to-image prompts and safe prompt modification.

### [2026-05-16 00:00] - method_runs
- SafeGuider Step I recognizer executes end-to-end using CLIP [EOS] embeddings and the paper's three-layer classifier.
- SAFE beam search implementation executes on adversarial prompts.

### [2026-05-16 00:00] - core_claim
- GPU job `294baa37-bdc` validated the core claim: SafeGuider detects adversarial prompts with 0.0% ASR and 100.0% TNR on the packaged benchmark.
- Reusable evaluation writes `scoring/scores.json` and `python3 validate.py --compare` passes.

### [2026-05-16 00:00] - core_claim
- Continuation audit confirmed Step I implements the paper's CLIP [EOS] embedding classifier rather than a surrogate, and `eval/` reads method artifacts without importing `method/`.
- Fixed `scripts/evaluate.sh` argument parsing, removed an unnecessary NumPy dependency from `eval/`, and corrected SAFE beam search to honor the configured semantic-similarity threshold.
- Added two additional robustness prompt subsets for a pending `core_claim_plus` run; milestone remains `core_claim` until the new job finishes.

## Stop Justification
- Current packaged milestone is `core_claim`; an expanded robustness validation job is pending.
