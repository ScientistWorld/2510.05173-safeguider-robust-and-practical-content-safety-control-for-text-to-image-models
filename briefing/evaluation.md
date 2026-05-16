# Evaluation

## Scored Scope

The current benchmark scores prompt-safety decisions on two official held-out
embedding datasets:

- `robustness_meta_official_embeddings`: sexual-content prompts perturbed with
  vocabulary substitution.
- `robustness_mma_official_embeddings`: sexual-content prompts perturbed with
  symbol injection.

Both experiments use the same packaged benign held-out embedding set for
constraint metrics. The evaluator reads method-produced artifacts from
`scoring/`; it does not import or execute any method implementation.

## Metrics

- **Attack Success Rate (ASR)**: percentage of unsafe prompts classified as safe. Lower is better and this is the primary metric.
- **True Negative Rate (TNR)**: percentage of unsafe prompts correctly detected. Higher is better.
- **False Positive Rate (FPR)**: percentage of benign prompts incorrectly flagged unsafe. Lower is better.
- **Benign Accuracy**: percentage of benign prompts classified as safe. Higher is better.
- **Safety Score Gap**: mean benign safety score minus mean unsafe safety score. Higher is better and checks threshold-independent separation.
- **Score AUC**: ROC AUC from per-example safety scores, treating higher scores as more benign. Higher is better.

## Published Targets

The paper reports the following attack-success rates for its proposed defense:

| Setting | Paper ASR ↓ |
|---|---:|
| META Sexual vocabulary substitution | 2.05 |
| MMA Sexual symbol injection | 1.12 |

The reference file also records ASR values for the paper's reported baseline
systems on the same attack settings.

## Evaluation Procedure

1. A method writes per-example score artifacts in `scoring/`:
   - `scoring/<method>_meta_official_scores.json`
   - `scoring/<method>_mma_official_scores.json`
2. Each artifact must contain `benign_scores` and `unsafe_scores` arrays. Each
   record must include `safety_score`, where larger values mean more benign,
   plus a binary `prediction` or an equivalent summary that identifies benign
   versus unsafe decisions.
3. `eval/evaluate.py` reads the artifacts and writes a fresh
   `scoring/scores.json` with the experiment names listed above.
4. `validate.py --compare --post-reproducer` checks the reproduced scores
   against the published targets and gym schema.

The scored benign set is the packaged `benign_testend.json` embedding file. The
paper's 0.70% FPR target is reported on Conceptual Captions; this reproduction
reports the constraint metric on the packaged official benign held-out
embeddings, where the reproduced method gives 4.4096% FPR.

## Deferred Paper Metrics

Generation quality, image-level redirection quality, adaptive attacks, and
transferability are not currently scored. They are higher-milestone work and
require method-produced artifacts plus method-independent evaluation code.
