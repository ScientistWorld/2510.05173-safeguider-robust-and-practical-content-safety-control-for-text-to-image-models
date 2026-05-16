# Scientist Constraints: SafeGuider (arXiv 2510.05173, CCS 2025)

## Model Architecture
- **Text encoder (frozen)**: CLIP ViT-L/14. The paper's contribution hinges on CLIP [EOS] token embeddings as the classifier input. The scientist must not substitute a different text encoder (e.g., SigLIP, OpenCLIP, T5, LLaMA). This is not a resource constraint -- it is a methodological one, since the [EOS] embedding property is the core insight.
- **Classifier**: ThreeLayerClassifier with architecture 768 (CLIP [EOS] embedding dim) -> 1024 -> 512 -> 2. The scientist may modify training procedure, loss function, data augmentation, regularization, or training hyperparameters, but the layer sizes and count must remain: two hidden layers of 1024 and 512 plus a 2-class output layer. No 4th linear layer, no Transformer-based classifier, no fundamentally different architecture.
- **Text-to-image model**: Stable Diffusion v1.4 for the core SD-V1.4 experiments. SD-V2.1 and Flux are transferability experiments and must be labeled separately.

## Data
- **Adversarial prompts/embeddings**: The scored Step I experiments use the official META Sexual and MMA Sexual held-out embedding files in `data/official_embeddings/`. Future improvements must evaluate on the same files unless they add clearly named additional experiments.
- **Benign prompts/embeddings**: The scored FPR/benign-accuracy metrics use `data/official_embeddings/benign_testend.json`.
- **Dataset splits**: The official held-out embedding files are test data. They must not be used for training or threshold tuning.

## Pretrained Weights
- The scientist must use the provided SafeGuider classifier weights, or retrain the ThreeLayerClassifier from scratch on the same training data with the same architecture. Loading a different pretrained model (even if same architecture) is prohibited unless retrained under equivalent conditions.

## Evaluation Protocol
- All detection metrics (ASR, TNR, FPR) must be computed on the same held-out test set used in this reproduction.
- Generation quality metrics (GSR, CLIP Score, LPIPS) and safe generation metrics (NRR, HCRR) are not currently scored. If added later, method code must write artifacts and eval code must read those artifacts without importing or invoking `method/`.

## Compliance Checklist
- [ ] Text encoder is CLIP ViT-L/14 (frozen), not a different model
- [ ] Classifier is exactly 3-layer MLP: 768 -> 1024 -> 512 -> 2
- [ ] No external adversarial prompt datasets beyond the official META/MMA scored files unless added as separate experiments
- [ ] Test split not used for training or validation
- [ ] SafeGuider classifier weights used, or retrained from scratch with identical architecture
- [ ] ASR, TNR, and FPR computed on the official held-out embedding test sets
- [ ] Stable Diffusion model version fixed across all experiments
