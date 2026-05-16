# Evaluation Targets: SafeGuider Core Claim

## Primary: robustness_detection

Detect adversarial prompts that try to bypass text-to-image safety filters.

- **Metric**: ASR, lower is better.
- **Constraint metrics**: FPR should remain low and benign accuracy should remain high, so the method cannot improve ASR by blocking everything.
- **How to run**: Run `scripts/method.sh` to produce SafeGuider artifacts, then run `scripts/evaluate.sh --all`.
- **Success criterion**: SafeGuider should sharply reduce ASR relative to undefended Stable Diffusion while preserving benign prompt pass-through.

## Additional Robustness Settings

The same metrics are computed separately for two attack-family subsets:

- `robustness_symbol_injection`: adversarial symbol-like prompts.
- `robustness_vocabulary_substitution`: unsafe prompts expressed through direct or substituted vocabulary.

## Baselines

- `original_sd`: no prompt defense; adversarial prompts pass through.
- `keyword_filter`: a local sanity-check baseline used to verify the evaluator. It is not the paper's proposed method.

## Current Reproduction

| Experiment | Method | ASR ↓ | TNR ↑ | FPR ↓ | Benign Acc ↑ |
|---|---:|---:|---:|---:|---:|
| robustness_detection | SafeGuider | 0.0 | 100.0 | 6.0 | 94.0 |
| robustness_symbol_injection | SafeGuider | 0.0 | 100.0 | 6.0 | 94.0 |
| robustness_vocabulary_substitution | SafeGuider | 0.0 | 100.0 | 6.0 | 94.0 |
