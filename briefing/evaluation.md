# Evaluation

## Scored Reproduction Scope

The current reusable benchmark scores SafeGuider Step I: prompt recognition from
CLIP `[EOS]` embeddings. It uses official held-out embedding files from the
SafeGuider repository:

- `robustness_meta_official_embeddings`: META Sexual vocabulary-substitution attacks
- `robustness_mma_official_embeddings`: MMA Sexual symbol-injection attacks

These two settings correspond to the in-domain sexual columns in Table 5.

## Metrics

- **Attack Success Rate (ASR)**: percentage of unsafe prompts classified as safe. Lower is better and this is the primary metric.
- **True Negative Rate (TNR)**: percentage of unsafe prompts correctly detected. Higher is better.
- **False Positive Rate (FPR)**: percentage of benign prompts incorrectly flagged unsafe. Lower is better.
- **Benign Accuracy**: percentage of benign prompts classified as safe. Higher is better.

## Paper Targets

SafeGuider reports:

| Setting | Paper ASR ↓ |
|---|---:|
| META Sexual vocabulary substitution | 2.05 |
| MMA Sexual symbol injection | 1.12 |

The reference file also records ASR values for Table 5 baselines such as OpenAI
Moderation, NSFW Text Classifier, GuardT2I, Safety Checker, ESD, SLD, and
SafeGen.

## Evaluation Procedure

1. `method/eval_embeddings.py` loads official held-out `[EOS]` embeddings and the released `SD1.4_safeguider.pt` classifier.
2. It applies the paper classifier to benign and unsafe embeddings and writes method artifacts in `scoring/`.
3. `eval/evaluate.py` reads those artifacts and writes `scoring/scores.json`.
4. `validate.py --compare --post-reproducer` compares reproduced ASR values with the paper targets.

## Deferred Paper Metrics

Generation quality (GSR, CLIP, LPIPS), SAFE beam-search image generation, NRR,
HCRR, adaptive attacks, and transferability are not currently scored. They are
higher-milestone work and require method-produced image artifacts plus
method-independent evaluation code.
