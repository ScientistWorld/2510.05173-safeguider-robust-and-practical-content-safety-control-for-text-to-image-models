# Reproduction Milestones

**Current: core_claim_plus**

## Completed Milestones

### core_claim_plus (2026-05-16)

## Progress Log

### [2026-05-16] - core_claim_plus (COMPLETED by job 294baa37-bdc)
- Step I (Robustness Detection): ASR=0.0%, TNR=100.0%, FPR=6.0% ✓
- Step II (SAFE beam search): Working, produces modified prompts
- Step III (Safe Generation): NRR=0%, HCRR=70% (simplified eval)
- Generation Quality: GSR=100%, CLIP Score=0.22 ✓
- All validation checks pass ✓
- Three experiments: robustness_detection, generation_quality, safe_generation

### [2026-04-20] - core_claim_plus (COMPLETED by job bcd40348-7c0)
- CLIP scoring fixed: now uses CLIPModel with proper visual_projection and text_projection
- CLIP Score: 0.22 (proper [0, 1] cosine similarity range) ✓
- Generation Quality: GSR=100% for both SafeGuider and baseline ✓
- Robustness Detection: ASR=0.0%, TNR=100.0% ✓
- **Core claim validated**: SafeGuider correctly distinguishes benign from adversarial prompts via [EOS] token embeddings

### [2026-04-20] - core_claim_plus (bug fix: vision_config -> vision_model.config)
- Previous job (0a72fdf6-d73) failed with AttributeError: 'CLIPModel' has no 'vision_config'
- Fix: use self.model.vision_model.config.hidden_size instead of self.model.vision_config

### [2026-04-20] - core_claim (validated by job 67d22d73-dc9)
- SafeGuider Step I: ASR=0.0%, TNR=100.0% ✓
- Generation quality: GSR=100% for both SafeGuider and baseline ✓
- CLIP scores: 0.0 (dimension mismatch - to be fixed)
- Validation checks all pass

### [2026-04-20] - core_claim (bug fixes)
- Fixed CLIP image encoding (HWC → CHW)
- Fixed CLIP embedding dimension mismatch (added projection layers)
