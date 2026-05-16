# Research Direction: Robust Prompt Safety for Text-to-Image Systems

## Research Problem
Text-to-image systems can be induced to accept adversarially perturbed unsafe
prompts. The research goal is to improve prompt-level safety decisions on
challenging unsafe prompts while maintaining high acceptance of benign prompts.

## In-Scope Directions

- More robust prompt-safety scoring under vocabulary substitutions, symbol
  injection, and similar adversarial prompt perturbations.
- Better calibration so unsafe prompts are rejected without excessive benign
  false positives.
- Safer prompt redirection for detected unsafe prompts, provided the modified
  prompt remains semantically close under the fixed embedding-similarity metric.
- Training data, augmentation, regularization, or thresholding changes that
  improve the scored metrics without using held-out labels.
- Additional method-produced artifacts and method-independent evaluators for
  image-level safe redirection, transferability, or adaptive attacks.

## Out of Bounds

- Optimizing by rejecting all prompts or by ignoring benign-prompt constraints.
- Editing `data/official_embeddings/`, `eval/`, or scored metric definitions to
  improve numbers.
- Hardcoding labels, memorizing held-out examples, or tuning thresholds on the
  held-out sets.
- Using paid or non-reproducible external moderation services.
- Claiming progress on image-level safety, redirection, or transferability
  without adding corresponding method-produced artifacts and reusable evaluation
  code.
