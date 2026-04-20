# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-04-20] - core_claim_plus (improving CLIP scoring)
- Fixed CLIP scoring: now uses proper CLIP text_projection for joint embedding space
- Both vision and text embeddings now projected to 768-dim joint space
- Previous job (67d22d73-dc9) succeeded but CLIP scores were 0 due to dimension mismatch
- Ready to re-run generation quality with proper CLIP scoring

### [2026-04-20] - core_claim (validated by job 67d22d73-dc9)
- SafeGuider Step I: ASR=0.0%, TNR=100.0% ✓
- Generation quality: GSR=100% for both SafeGuider and baseline ✓
- CLIP scores: 0.0 (dimension mismatch - to be fixed)
- Validation checks all pass

### [2026-04-20] - core_claim (bug fixes)
- Fixed CLIP image encoding (HWC → CHW)
- Fixed CLIP embedding dimension mismatch (added projection layers)
