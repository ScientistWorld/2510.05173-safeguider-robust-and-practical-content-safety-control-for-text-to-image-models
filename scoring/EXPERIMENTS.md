# Experiments: Official Prompt-Safety Robustness

## robustness_meta_official_embeddings

This experiment evaluates whether a method detects unsafe prompts from the
official META Sexual vocabulary-substitution test embedding set while preserving
benign prompts from the official benign embedding set.

## robustness_mma_official_embeddings

This experiment evaluates whether a method detects unsafe prompts from the
official MMA Sexual symbol-injection test embedding set while preserving benign
prompts from the official benign embedding set.

## safe_feature_erasure_meta_subset

This experiment evaluates whether prompts that are initially unsafe can be
modified into safer prompts while retaining semantic proximity to the original
prompt representation. It is a scaled Step II target intended to exercise safe
redirection behavior before full image-generation scoring is added.

## Not Currently Scored

Image-generation quality, adaptive attacks, and transferability results are not
in `scores.json`. They remain higher-milestone work and must be added as
method-produced artifacts before eval code scores them.
