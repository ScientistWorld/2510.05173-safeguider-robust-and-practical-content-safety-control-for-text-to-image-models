# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-20] - core_claim (fixing bug, re-submitting)
- Fixed CLIP image encoding bug: `arr.transpose(2, 0, 1)` added to convert HWC to CHW format
- Previous job (69072280-7ec) failed with: `ValueError: Input image size (224*3) doesn't match model (224*224)`
- Root cause: numpy arrays were (H, W, C) but CLIP expects (C, H, W)

### [2026-04-20] - core_claim (initial)
- SafeGuider Step I (embedding-level recognizer) validated on GPU
- ASR=0.0% on adversarial prompts (vs paper's 5.48%) ✓
- TNR=100.0% on adversarial prompts (vs paper's 94.52%) ✓
- Safety score gap=0.538 between benign and adversarial [EOS] embeddings ✓
- Validation checks all pass (reference.json, scores.json, structure)
- Shared/ references fixed in committed code

### [2026-04-19] - method_runs
- SafeGuider's two-step approach fully implemented:
  - Step I: Three-layer classifier (768→1024→512→2) on [EOS] embeddings
  - Step II: SAFE beam search (K=6, D=25) with dual-objective
  - Pre-trained weights: SD1.4_safeguider.pt (5.2MB)
- Proper eval/method separation maintained (eval calls method as subprocess)
- GPU validation successful (81ded542-bd0)
