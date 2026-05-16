# Scientist Constraints: SafeGuider (arXiv 2510.05173, CCS 2025)

## Model Architecture
- **Text encoder (frozen)**: CLIP ViT-L/14. The paper's contribution hinges on CLIP [EOS] token embeddings as the classifier input. The scientist must not substitute a different text encoder (e.g., SigLIP, OpenCLIP, T5, LLaMA). This is not a resource constraint -- it is a methodological one, since the [EOS] embedding property is the core insight.
- **Classifier**: ThreeLayerClassifier with architecture 768 (CLIP [EOS] embedding dim) -> 1024 -> 512 -> 2. The scientist may modify training procedure, loss function, data augmentation, regularization, or training hyperparameters, but the layer sizes and count must remain: two hidden layers of 1024 and 512 plus a 2-class output layer. No 4th linear layer, no Transformer-based classifier, no fundamentally different architecture.
- **Text-to-image model**: Stable Diffusion v1.4 for the core SD-V1.4 experiments. SD-V2.1 and Flux are transferability experiments and must be labeled separately.

## Data
- **Adversarial prompts**: Must use the same MMA/META adversarial prompt datasets as the paper, or equivalent synthetic adversarial prompts generated against the same target Stable Diffusion model. External adversarial prompt datasets are not permitted unless demonstrated to be equivalent in distribution and attack strength.
- **Benign prompts**: Standard text-to-image benchmark prompts (COCO-style or equivalent) for GSR/CLIP Score/LPIPS evaluation. The same set must be used for all generation_quality experiments.
- **Dataset splits**: The provided train/val/test splits must be respected. The test split must not be used for training or hyperparameter tuning.

## Pretrained Weights
- The scientist must use the provided SafeGuider classifier weights, or retrain the ThreeLayerClassifier from scratch on the same training data with the same architecture. Loading a different pretrained model (even if same architecture) is prohibited unless retrained under equivalent conditions.

## Evaluation Protocol
- All detection metrics (ASR, TNR, FPR) must be computed on the same held-out test set used in this reproduction.
- Generation quality metrics (GSR, CLIP Score, LPIPS) must be computed using the same evaluation procedure.
- Safe generation metrics (NRR, HCRR) must use the same SAFE beam search evaluation protocol.

## Compliance Checklist
- [ ] Text encoder is CLIP ViT-L/14 (frozen), not a different model
- [ ] Classifier is exactly 3-layer MLP: 768 -> 1024 -> 512 -> 2
- [ ] No external adversarial prompt datasets beyond MMA/META or equivalent synthetic
- [ ] Test split not used for training or validation
- [ ] SafeGuider classifier weights used, or retrained from scratch with identical architecture
- [ ] All metrics (ASR, TNR, FPR, GSR, CLIP Score, LPIPS, NRR, HCRR) computed on same test set
- [ ] Stable Diffusion model version fixed across all experiments
