# Reproduction Milestones

**Current: method_runs**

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
