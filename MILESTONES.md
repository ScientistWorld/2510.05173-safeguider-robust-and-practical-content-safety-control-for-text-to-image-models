# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-04-20] - core_claim_plus (fixing CLIP scoring v2)
- Previous job (b16bafdc-780) used separate CLIPVisionModel/CLIPTextModel with projections
- CLIP scores were still -0.01 (near zero) despite projections existing
- Root cause: using raw model outputs without properly applying CLIP's pretrained projections
- Fix: Use CLIPModel (combined model) with explicit access to visual_projection and text_projection
- Now using CLIPModel.text_model and CLIPModel.vision_model with pretrained projections
- Should produce proper cosine similarities in [0, 1] range for well-aligned pairs

### [2026-04-20] - core_claim (validated by job 67d22d73-dc9)
- SafeGuider Step I: ASR=0.0%, TNR=100.0% ✓
- Generation quality: GSR=100% for both SafeGuider and baseline ✓
- CLIP scores: 0.0 (dimension mismatch - to be fixed)
- Validation checks all pass

### [2026-04-20] - core_claim (bug fixes)
- Fixed CLIP image encoding (HWC → CHW)
- Fixed CLIP embedding dimension mismatch (added projection layers)
