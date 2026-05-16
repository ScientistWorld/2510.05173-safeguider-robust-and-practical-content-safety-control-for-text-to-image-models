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

## Stop Justification
- Completed at milestone `core_claim`; core detection claim is reproduced and the environment is packaged for future agents.
