# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with completed scores for the two
official prompt-safety robustness experiments. The claimed milestone is
justified: existing artifacts reproduce the paper's main Step I ASR claim on
META Sexual and MMA Sexual held-out embeddings, with benign-side constraint
metrics present.

## Issues Found

- Minor: method-agnostic guidance files leaked implementation details that would
  bias from-scratch scientist agents.
- Minor: `scripts/evaluate.sh` could only score the reproduced paper method or a
  local keyword sanity baseline, even though the artifact format is general.
- Minor: tracked paper artifacts were stored at the workspace root, and an
  unused base tarball was tracked at root.
- Minor: `scripts/download.sh` lacked an estimated size comment and did not wrap
  HuggingFace downloads in explicit idempotent guards.

## Fixes Applied

- Rewrote `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`,
  `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and
  `scoring/DIRECTION.md` to keep problem/evaluation guidance method-agnostic.
- Generalized `eval/evaluate.py` so any method with complete artifacts named
  `scoring/<method>_meta_official_scores.json` and
  `scoring/<method>_mma_official_scores.json` can be scored.
- Moved the tracked paper PDF and markdown text into `paper/`, removed the
  unused root tarball, and ignored generated upstream embedding dumps.
- Hardened `scripts/download.sh` with explicit size guidance and idempotent
  guards around model downloads.

## Final Judgment

The scoped gym is ready for use. It cleanly evaluates prompt-safety decision
artifacts in both improve and from-scratch modes, and the visible scoring
includes both benefit metrics and benign-side constraints. The main limitation
is scope: image generation, safe redirection, and transferability claims remain
documented as higher-milestone work and are not scored.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: only the prompt-safety decision experiments are scored.
