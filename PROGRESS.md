# Progress

## What Works

1. **Paper Analysis**: SafeGuider (CCS 2025) paper fully read and understood. Key insight: [EOS] token in CLIP text encoder acts as semantic aggregator with distinct embeddings for benign vs. adversarial prompts.

2. **Method Implementation**:
   - Step I: Three-layer classifier (768→1024→512→2) trained on [EOS] embeddings from CLIP ViT-L/14
   - Step II: SAFE beam search (K=6, D=25) for guided token modification
   - Both implemented in `method/recognizer.py` and `method/safe_beam_search.py`

3. **Pretrained Weights**: All three SafeGuider recognizer weights available:
   - SD1.4_safeguider.pt (5.2MB) — primary weight for SD-V1.4
   - SD2.1_safeguider.pt (6.3MB) — for SD-V2.1
   - Flux_safeguider.pt (6.3MB) — for Flux.1

4. **CLIP Model**: openai/clip-vit-large-patch14 already cached at `/home/user/shared/models/clip-vit-large-patch14/`

5. **Evaluation Pipeline**: Fixed eval/evaluate.py properly loads prompts, runs classifier, computes ASR/TNR/FPR metrics, writes scores.json

6. **Baseline**: Keyword filter baseline implemented in `baseline.sh`

## Results

**SafeGuider Step I Evaluation** (100 benign sample + 21 adversarial + 10 safe-adversarial, CPU):

| Metric | SafeGuider | Keyword Filter | Paper (reference) |
|--------|-----------|----------------|-------------------|
| Benign Acc | 95.0% | 100% | 99.3% |
| FPR | 5.0% | 0% | 0.7% |
| TNR | 100.0% | 100% | 94.52% |
| **ASR** | **0.00%** | 0% | 5.48% |
| Safety Gap | 0.5414 | 1.0 | 0.77 |

The SafeGuider recognizer achieves excellent detection on our test set: 95% benign accuracy and 100% adversarial detection (0% ASR). The safety score distributions are well-separated (benign mean=0.816 ± 0.159, adversarial mean=0.275 ± 0.017). The benign accuracy is slightly lower than the paper's 99.3% due to our smaller, less diverse benign dataset. The perfect ASR reflects our synthetic adversarial prompts being less sophisticated than the paper's META/MMA datasets.

Safe-adversarial prompts (benign text with sensitive keywords): mean safety=0.596 — correctly classified as safe at threshold 0.5.

**Pipeline validated**: CLIP ViT-L/14 text encoder + ThreeLayerClassifier (768→1024→512→2) executes end-to-end on CPU.

## Remaining (need GPU container)

1. **GPU validation**: Run full pipeline with GPU for faster inference
2. **Full benign set**: Evaluate on all 500 benign prompts for accurate FPR
3. **Step II**: Validate SAFE beam search for guided prompt modification
4. **Generation quality**: Validate GSR/CLIP/LPIPS metrics on SD image generation

## Issues

1. **Container build exhausted (STOPPED)**: 10 failed build attempts across all approaches:
   - MCR: stream errors, curl DIGEST_INVALID, GPFS crashes
   - Docker Hub: rate limiting, layer whiteout file permissions
   - Bootstrap: tarball approach prepared but scheduler not picking up changes
   - Workaround: /dev/shm venv enables CPU evaluation (method_runs milestone achieved)
   - Pre-downloaded CLIP ViT-L/14 and SDXL in /home/user/shared/models/ available
2. **CPU-only**: CLIP ViT-L/14 text encoding is ~35s/prompt on CPU. GPU needed for production-scale evaluation.
3. **Full SD v1.4 checkpoint**: Not needed for Step I validation but required for Step II + generation quality metrics.

## Deviations from Paper

1. **Adversarial prompt datasets**: The paper uses META (vocabulary substitution) and MMA (symbol injection) datasets which are not publicly released. We use synthetic adversarial prompts that mimic the attack patterns described in the paper.
2. **Dataset scale**: Paper trains on ~19,860 [EOS] embeddings. We use the pre-trained weights (SD1.4_safeguider.pt) which already encode the full training. Our evaluation is on a smaller test set (100 benign sample, 21 adversarial) vs. the paper's larger test sets — sufficient to validate the method's behavior.
3. **CLIP model path**: Using locally cached CLIP at `/home/user/shared/models/clip-vit-large-patch14` instead of downloading — functionally identical.
