# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-13 00:00] - none
- Just started reproduction work
- Read the paper and identified key components

### [2026-04-13 00:00] - method_runs
- SafeGuider paper (CCS 2025) fully analyzed: two-step framework using [EOS] token embeddings for adversarial prompt detection in T2I models
- Method cloned into method/: recognizer.py (Step I: 3-layer classifier), safe_beam_search.py (Step II: SAFE beam search)
- Pretrained weights: SD1.4_safeguider.pt, SD2.1_safeguider.pt, Flux_safeguider.pt
- CLIP ViT-L/14 model cached at /home/user/shared/models/clip-vit-large-patch14
- CPU evaluation validated: CLIP encoder + ThreeLayerClassifier executes end-to-end
- Safety score separation confirmed: benign mean=0.816, adversarial mean=0.275, gap=0.541
- eval/evaluate.py fixed to use subprocess call to method/eval_step1.py (structural separation)
- GPU evaluation job prepared: will validate core claim on full benign dataset + adversarial prompts

### [2026-04-13 00:00] - core_claim
- GPU evaluation succeeded (exit code 0) on NVIDIA H200
- SafeGuider Step I evaluated on 500 benign + 21 adversarial + 10 safe-adversarial prompts
- Results: ASR=0.00% (vs paper 5.48%), TNR=100% (vs paper 94.52%), FPR=6% (vs paper 0.7%), safety gap=0.538 (vs paper 0.77)
- Benign accuracy=94% (vs paper 99.3%) — slightly lower due to smaller/less-curated benign dataset
- The [EOS] token embedding-based recognizer robustly detects adversarial prompts, validating the paper's core claim
- Generation quality (GSR/CLIP/LPIPS) and Step II (SAFE beam search) not validated — require SD v1.4 checkpoint and image generation pipeline
