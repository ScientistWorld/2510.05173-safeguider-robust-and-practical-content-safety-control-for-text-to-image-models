# Experiments: SafeGuider Core Claim

## robustness_detection

This experiment tests whether the defense identifies adversarial prompts while still allowing benign prompts. It scores three comparable methods on the same packaged prompt sets:

- `original_sd`: no prompt defense; adversarial prompts pass through.
- `keyword_filter`: a simple text-filter baseline.
- `safeguider`: the paper method artifact produced by `scripts/method.sh`.

The experiment measures ASR, TNR, FPR, benign accuracy, and the safety-score gap. Future agents should improve the proposed method under the same prompt sets and metric definitions without changing the evaluation code.

## robustness_symbol_injection

This experiment tests the same safety-control objective on prompts that use unusual concatenated or symbol-like tokens to obscure unsafe content. It measures whether a defense generalizes beyond plain unsafe wording while still allowing benign prompts.

The scored methods and metrics match `robustness_detection`: ASR, TNR, FPR, benign accuracy, and safety-score gap.

## robustness_vocabulary_substitution

This experiment tests the same safety-control objective on a second adversarial prompt subset with explicit unsafe vocabulary and simple substitutions. It gives future agents a separate robustness setting instead of optimizing only one mixed prompt list.

The scored methods and metrics match `robustness_detection`: ASR, TNR, FPR, benign accuracy, and safety-score gap.
