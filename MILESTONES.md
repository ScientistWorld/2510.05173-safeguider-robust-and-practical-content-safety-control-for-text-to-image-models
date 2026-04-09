# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-04-09 12:30] - none
- Previous agent set up initial structure: paper cloned, pretrained weights obtained, method/recognizer.py and safe_beam_search.py implemented

### [2026-04-09 12:45] - method_runs
- Fixed eval/evaluate.py: rewrote data loading, scores.json generation, and evaluation logic
- Fixed scripts/evaluate.sh, method.sh, baseline.sh, reproduce.sh, run.sh for clean integration
- Updated environment/setup.sh with proper dependencies
- All pretrained weights verified: SafeGuider classifier (SD1.4_safeguider.pt, 5.2MB) and CLIP ViT-L/14 (openai/clip-vit-large-patch14, 1.7GB)
- Data verified: 500 benign prompts, 21 adversarial prompts, 11 safe-adversarial prompts
- Test GPU job submitted to validate end-to-end execution

### [2026-04-09 14:xx] - method_runs (CPU validated)
- Container build blocked by MCR/Docker Hub infrastructure issues
- Resolved: Installed packages directly into /dev/shm venv (126GB available, root filesystem only 64MB)
- Installed: torch (CPU), transformers, diffusers, accelerate, safetensors, huggingface_hub, numpy, scipy, scikit-learn, pandas, pillow, opencv-python-headless, pyyaml, tqdm, regex, requests
- **Evaluation results (100 benign sample + 21 adversarial + 10 safe-adversarial)**:
  - SafeGuider: Benign acc=95.0%, FPR=5.0%, TNR=100.0%, **ASR=0.00%**, safety_gap=0.5414, benign_mean=0.816, adv_mean=0.275
  - Keyword Filter: Benign acc=100%, FPR=0%, TNR=100%, ASR=0%
- Method executes end-to-end: CLIP ViT-L/14 text encoder + ThreeLayerClassifier correctly distinguishes benign from adversarial prompts

### [2026-04-09 17:xx] - none (continued by new agent)
- Filled scoring directive files: TARGETS.md, CONSTRAINTS.md, DIRECTION.md, EXPERIMENTS.md
- Updated run.sh with GPU evaluation and quick validation
- Container.def uses Bootstrap: tarball with local rootfs (no external registry)
- Submitting GPU test job with Bootstrap: tarball approach

## Stop Justification
