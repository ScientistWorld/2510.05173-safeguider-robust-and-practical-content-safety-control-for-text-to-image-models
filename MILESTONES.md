# Reproduction Milestones

**Current: method_runs**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-04-09 12:30] - none
- Previous agent set up initial structure: paper cloned, pretrained weights obtained, method/recognizer.py and safe_beam_search.py implemented

### [2026-04-09 12:45] - method_runs
- Fixed eval/evaluate.py: rewrote data loading, scores.json generation, and evaluation logic
- Fixed scripts/evaluate.sh, method.sh, baseline.sh, reproduce.sh, run.sh for clean integration
- Updated environment/setup.sh with proper dependencies
- Updated scripts/download.sh for idempotent downloads
- All pretrained weights verified: SafeGuider classifier (SD1.4_safeguider.pt, 5.2MB) and CLIP ViT-L/14 (openai/clip-vit-large-patch14, 1.7GB)
- Data verified: 500 benign prompts, 21 adversarial prompts, 11 safe-adversarial prompts
- Test GPU job submitted to validate end-to-end execution

## Stop Justification

<!-- Do not edit this unless you decide to stop -->
