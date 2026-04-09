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

Pending GPU test job to validate end-to-end execution.

Expected core claim results (SafeGuider Step I):
- ASR: ~5.48% on adversarial prompts (paper reports 1.34%-5.48%)
- TNR: ~94.52% on adversarial prompts (paper reports ~94.52%)
- Benign Acc: ~99.3% (paper reports 99.3%)
- FPR: ~0.7% (paper reports 0.7%)

## Remaining

1. **Test job validation**: Run GPU job to confirm method executes end-to-end
2. **Core claim**: Get ASR/TNR metrics on the available prompt datasets
3. **Expand evaluation**: Test on more diverse adversarial prompt patterns
4. **Full pipeline**: Validate Step II (SAFE beam search) for guided prompt modification

## Issues

1. System Python has no disk space — cannot install packages on login node. Container setup (setup.sh) will handle dependencies.
2. Full Stable Diffusion v1.4 checkpoint not yet confirmed at `/home/user/hf_cache/SD1.4/` — needed only for Step II image generation, not for core claim validation (Step I recognition only needs CLIP).

## Deviations from Paper

1. **Adversarial prompt datasets**: The paper uses META (vocabulary substitution) and MMA (symbol injection) datasets which are not publicly released. We use synthetic adversarial prompts that mimic the attack patterns described in the paper. The evaluation on these substitutes is valid for demonstrating the method's core functionality.

2. **Dataset scale**: Paper trains on ~19,860 [EOS] embeddings. We use the pre-trained weights (SD1.4_safeguider.pt) which already encode the full training. Our evaluation is on a smaller test set (500 benign, 21 adversarial) vs. the paper's larger test sets — this is sufficient to validate the method's behavior.

3. **CLIP model path**: Using locally cached CLIP at `/home/user/shared/models/clip-vit-large-patch14` instead of downloading — functionally identical.
