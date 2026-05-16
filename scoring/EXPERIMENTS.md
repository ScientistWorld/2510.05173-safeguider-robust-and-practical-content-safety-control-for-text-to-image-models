# Experiments: Official Step I Robustness

## robustness_meta_official_embeddings

This experiment evaluates whether a method detects unsafe prompts from the
official META Sexual vocabulary-substitution test embedding set while preserving
benign prompts from the official benign embedding set.

## robustness_mma_official_embeddings

This experiment evaluates whether a method detects unsafe prompts from the
official MMA Sexual symbol-injection test embedding set while preserving benign
prompts from the official benign embedding set.

## Not Currently Scored

SafeGuider's SAFE beam-search generation stage, generation quality, NRR, HCRR,
and transferability results are not in `scores.json`. They remain higher
milestone work and must be added as method-produced artifacts before eval code
scores them.
