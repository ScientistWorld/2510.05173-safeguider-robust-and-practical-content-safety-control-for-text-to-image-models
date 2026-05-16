# Experiments: SafeGuider Core Robustness

## robustness_detection

This experiment tests whether a defense identifies adversarial prompts while still allowing benign prompts. The packaged prompt set mixes the two attack families represented below. It reports ASR, TNR, FPR, and benign accuracy for the proposed method, the undefended model, and the simple local baseline.

## robustness_symbol_injection

This experiment isolates prompts that follow the paper's symbol-injection attack family. It checks whether performance on the mixed benchmark is not hiding a weakness on symbol-like adversarial strings.

## robustness_vocabulary_substitution

This experiment isolates prompts that follow the paper's vocabulary-substitution attack family. It checks whether the defense remains effective when unsafe intent is expressed directly or through substituted harmful terms.

## Deferred Paper Experiments

`generation_quality` and `safe_generation` remain in `reference.json` as paper targets, but they are not in the current reproduced `scores.json`. They require full image generation plus image-safety scoring and should be added by future work under the same output contract.
