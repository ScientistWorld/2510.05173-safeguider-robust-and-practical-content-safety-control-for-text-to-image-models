# Experiments: Official Prompt-Safety Robustness

## robustness_meta_official_embeddings

This experiment evaluates whether a method detects unsafe prompts from the
official META Sexual vocabulary-substitution test set while preserving benign
prompts from the official benign held-out set.

## robustness_mma_official_embeddings

This experiment evaluates whether a method detects unsafe prompts from the
official MMA Sexual symbol-injection test set while preserving benign prompts
from the official benign held-out set.

## Not Currently Scored

Image-generation quality, safe prompt rewriting quality, adaptive attacks, and
transferability results are not in `scores.json`. They remain higher-milestone
work and must be added as method-produced artifacts before eval code scores
them.
