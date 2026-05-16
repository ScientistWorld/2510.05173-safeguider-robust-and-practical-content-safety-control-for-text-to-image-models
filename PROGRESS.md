# Progress

## What Works

- Implemented SafeGuider Step I with the paper's CLIP `[EOS]` embedding classifier architecture (`768 -> 1024 -> 512 -> 2`) and released SD1.4 classifier weights.
- Added official held-out embedding evaluations for the paper's META Sexual and MMA Sexual settings.
- Kept evaluation method-independent: `method/` writes SafeGuider artifacts, and `eval/` reads those artifacts to produce `scoring/scores.json`.
- Removed the unused generation-quality eval wrapper that called `method/` directly.
- Simplified downloads to the released SafeGuider weights required by the current reproduction path.

## Current Experiments

| Experiment | Paper ASR ↓ | Reproduced ASR ↓ | Reproduced TNR ↑ | Reproduced benign acc ↑ | Artifact |
|---|---:|---:|---:|---:|---|
| `robustness_meta_official_embeddings` | 2.05 | 1.448 | 98.552 | 95.5904 | `scoring/safeguider_meta_official_scores.json` |
| `robustness_mma_official_embeddings` | 1.12 | 1.000 | 99.000 | 95.5904 | `scoring/safeguider_mma_official_scores.json` |

Compute job `33af9db3-7d0` ran `scripts/reproduce.sh` inside the packaged
container and then passed `python3 validate.py --compare --post-reproducer`.

The local keyword-filter sanity baseline is deliberately weak on the official
attack sets: META ASR 99.276% and MMA ASR 79.000%, with 0.000% FPR. This
confirms the scored prompt-recognition task is not solved by a trivial keyword
blocklist.

## Audit Fixes In This Continuation

- Replaced tiny synthetic prompt sets as the scored target with official
  SafeGuider embedding test data.
- Removed local keyword-filter values from `reference.json`; the keyword filter
  now writes a separate sanity-check artifact.
- Removed deferred generation and safe-generation experiments from
  `reference.json` so the paper reference reflects the currently scored gym.
- Moved official embedding data into `data/official_embeddings/` to preserve the
  problem/method separation.
- Updated setup and download scripts for the actual current dependencies.

## Remaining Work For Higher Milestones

- Validate Step II SAFE beam search end-to-end with image generation artifacts.
- Add method-independent generation-quality evaluation for GSR, CLIP, and LPIPS.
- Add image-safety scoring for NRR/HCRR.
- Add SD2.1 and Flux transferability experiments.

## Deviations From The Full Paper

- The current scored reproduction covers Step I prompt recognition only.
- It uses official precomputed CLIP `[EOS]` embeddings from the authors'
  repository rather than recomputing embeddings in the scored job. This preserves
  the paper's Step I classifier computation while avoiding unnecessary CLIP
  inference.
- Step II/generation claims are documented but not scored in the current
  `scores.json`.
