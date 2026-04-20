# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-20] - core_claim (fixing bug #2, re-submitting)
- Fixed CLIP embedding dimension mismatch: added nn.Linear projection from vision (1024) to text (768) dimension
- Previous job (ce8ec27c-eae) failed with: `RuntimeError: The size of tensor a (768) must match the size of tensor b (1024)`
- Root cause: CLIP ViT-L/14 vision encoder outputs 1024-dim, text encoder outputs 768-dim
- Fix: Added vision_projection layer in CLIPScorer.__init__

### [2026-04-20] - core_claim (fixing bug #1, re-submitting)
- Fixed CLIP image encoding bug: `arr.transpose(2, 0, 1)` added to convert HWC to CHW format
- Previous job (69072280-7ec) failed with: `ValueError: Input image size (224*3) doesn't match model (224*224)`

### [2026-04-20] - core_claim (initial)
- SafeGuider Step I (embedding-level recognizer) validated on GPU
- ASR=0.0% on adversarial prompts (vs paper's 5.48%) ✓
- TNR=100.0% on adversarial prompts (vs paper's 94.52%) ✓
- Safety score gap=0.538 between benign and adversarial [EOS] embeddings ✓
- Validation checks all pass (reference.json, scores.json, structure)

### [2026-04-19] - method_runs
- SafeGuider's two-step approach fully implemented:
  - Step I: Three-layer classifier (768→1024→512→2) on [EOS] embeddings
  - Step II: SAFE beam search (K=6, D=25) with dual-objective
  - Pre-trained weights: SD1.4_safeguider.pt (5.2MB)
- Proper eval/method separation maintained (eval calls method as subprocess)
- GPU validation successful (81ded542-bd0)
