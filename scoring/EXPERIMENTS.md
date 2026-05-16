# Experiments: SafeGuider Core Claim

## robustness_detection

This experiment tests whether the defense identifies adversarial prompts while still allowing benign prompts. It scores three comparable methods on the same packaged prompt sets:

- `original_sd`: no prompt defense; adversarial prompts pass through.
- `keyword_filter`: a simple text-filter baseline.
- `safeguider`: the paper method artifact produced by `scripts/method.sh`.

The experiment measures ASR, TNR, FPR, benign accuracy, and the safety-score gap. Future agents should improve the proposed method under the same prompt sets and metric definitions without changing the evaluation code.
