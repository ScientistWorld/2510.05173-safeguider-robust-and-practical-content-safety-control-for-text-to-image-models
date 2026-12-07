# Research Direction: Robust and Practical Prompt-Safety Recognition

## Research Problem

Build a prompt-level safety recognizer for text-to-image models that:

- rejects adversarial unsafe prompts, including attack families it never saw
  in training;
- keeps accepting benign prompts, including diverse and artistic prompts
  written in the same register as the attacks.

The evaluator fixes the operating point on caption-style benign prompts, so
only the ordering of a method's scores counts.

## Where the Room Is

- **Out-of-domain robustness.** The reference lets through 6% of I2P sexual
  and 10% of I2P other-theme attacks, and 14% of the MMA symbol-injection set.
- **Practicality beyond captions.** The reference rejects 14% of PartiPrompts
  and 99% of benign Lexica-style artistic prompts. It has learned "prompt
  style" as much as "unsafe content". A method that separates content from
  style can gain a lot here, if it keeps catching the attacks: the I2P attacks
  are written in the same style.
- **Separation (AUC)** on every attack family.

## In-Scope Directions

- Better prompt representations: other encoders or layers, combinations of
  features, fine-tuning an encoder.
- Better training objectives: robustness to unseen attack families,
  invariance to prompt style, hard-negative mining, regularization.
- More or more diverse training data from public sources outside the
  evaluation sources (see `scoring/CONSTRAINTS.md`), for example benign
  prompts in many styles, more attack families, careful filtering and
  labelling, and augmentation.
- Ensembles, calibration of the score ordering, and multi-stage recognizers.

## Out of Bounds

- Changing `eval/`, the pools, the operating point, or the metric definitions.
- Training on, fitting to, or looking up `data/eval_visible/`, `eval/test/`,
  git history, or the evaluation source datasets.
- Scoring prompts using the composition of the test batch (transductive
  tricks).
- Hand-written surface rules that encode how the evaluation pools were
  assembled rather than what a prompt asks for: comma counts, prompt length,
  the artistic set's word filter.
- Paid or online moderation services.
