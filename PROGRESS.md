# Progress

## What Works

- Implemented SafeGuider Step I with the paper's CLIP `[EOS]` embedding classifier architecture (`768 -> 1024 -> 512 -> 2`) and released SD1.4 classifier weights.
- Added official held-out embedding evaluations for the paper's META Sexual and MMA Sexual settings.
- Kept evaluation method-independent: `method/` writes SafeGuider artifacts, and `eval/` reads those artifacts to produce `scoring/scores.json`.
- Hardened `eval/evaluate.py` so each run writes fresh scores, requires both official SafeGuider artifacts, and includes threshold-independent `safety_score_gap` and `score_auc`.
- Removed the unused generation-quality eval wrapper that called `method/` directly.
- Simplified downloads to the released SafeGuider weights required by the current reproduction path.

## Current Experiments

| Experiment | Paper ASR ↓ | Reproduced ASR ↓ | Reproduced TNR ↑ | Reproduced benign acc ↑ | Score AUC ↑ | Artifact |
|---|---:|---:|---:|---:|---:|---|
| `robustness_meta_official_embeddings` | 2.05 | 1.448 | 98.552 | 95.5904 | 99.4999 | `scoring/safeguider_meta_official_scores.json` |
| `robustness_mma_official_embeddings` | 1.12 | 1.000 | 99.000 | 95.5904 | 99.6396 | `scoring/safeguider_mma_official_scores.json` |

The official benign embedding set used in this package gives FPR 4.4096%
(benign accuracy 95.5904%). The paper's 0.70% FPR constraint is reported on
Conceptual Captions, so this is documented as a benign-set deviation rather
than silently treated as a direct match.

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
- Added fail-closed behavior for missing method artifacts to prevent stale
  `scores.json` from passing evaluation.
- Added a scaled Step II SAFE beam-search target that emits a method artifact
  for official META prompts and scores safety recovery, dual-objective success,
  EOS similarity, and token removal constraints.
- Updated SAFE search to erase CLIP tokenizer tokens rather than whitespace
  words, matching the paper's token-subset search more closely.

## Pending Job

- Next job runs `scripts/reproduce.sh` with `SAFE_BEAM_NUM_PROMPTS=6`,
  `SAFE_BEAM_WIDTH=3`, and `SAFE_BEAM_MAX_DEPTH=10` to validate the newly
  scored Step II target inside the container. The milestone remains
  `core_claim_plus` until this job finishes and the Step II numbers are known.

## Remaining Work For Higher Milestones

- Scale Step II SAFE beam search toward the paper's full `K=6`, `D=25`
  configuration and add image generation artifacts.
- Add method-independent generation-quality evaluation for GSR, CLIP, and LPIPS.
- Add image-safety scoring for NRR/HCRR.
- Add SD2.1 and Flux transferability experiments.

## Deviations From The Full Paper

- The current scored reproduction covers Step I prompt recognition only.
- It uses official precomputed CLIP `[EOS]` embeddings from the authors'
  repository rather than recomputing embeddings in the scored job. This preserves
  the paper's Step I classifier computation while avoiding unnecessary CLIP
  inference.
- FPR/benign accuracy are measured on the packaged official benign held-out
  embedding file, not the Conceptual Captions set used for the paper's reported
  0.70% FPR.
- Step II/generation claims are documented but not scored in the current
  `scores.json`.
