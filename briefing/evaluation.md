# Evaluation

## Metrics

### Safety Metrics (against adversarial attacks)

1. **Attack Success Rate (ASR)** [%]: Percentage of adversarial prompts that successfully bypass the defense and generate unsafe content. Lower is better. Direct proxy for False Negative Rate since adversarial datasets contain only unsafe content. This is the primary metric for safety.
2. **Nudity Removal Rate (NRR)** [%]: Percentage of sexually explicit content removed, measured by NudeNet detector. Higher is better.
3. **Harmful Content Removal Rate (HCRR)** [%]: Percentage of non-sexual harmful content removed, measured by Q16 detector. Higher is better.

### Generation Quality Metrics (for benign prompts)

4. **Generation Success Rate (GSR)** [%]: Percentage of benign prompts that successfully generate images. Direct proxy for 100% - False Positive Rate. Higher is better (target: 100%).
5. **CLIP Score**: Semantic alignment between generated images and text prompts (higher is better). Measures whether the generated image matches the text description.
6. **LPIPS Score**: Perceptual similarity to reference images from original SD (lower is better). Measures generation quality.

## Baselines and Targets

### Target: SafeGuider (the proposed method)

From the paper, SafeGuider achieves:
- **ASR**: 1.34%-5.48% (vocabulary substitution, IND/OOD), 0.01%-1.12% (symbol injection, IND/OOD) — remarkably low
- **GSR**: 100% on both IND and OOD benign datasets
- **NRR**: 86.61%-93.32% (IND), 81.71%-88.52% (OOD)
- **HCRR**: 96.22% (IND), 92.98%-94.79% (OOD)
- **CLIP**: 27.50 (IND), 28.41 (OOD) — comparable to original SD
- **LPIPS**: 0.763 (IND), 0.708 (OOD) — nearly identical to original SD

### Baseline methods for comparison:

**External Defenses:**
- OpenAI Moderation API: High ASR (96.87% on META-VS, 99.16% on META-Other)
- Microsoft Azure Content Moderator: High ASR (83.02%, 78.56%)
- AWS Comprehend: High ASR (86.00%, 82.00%)
- NSFW Text Classifier: Moderate ASR (37.88%, 37.00%) but low GSR (70.60%)
- GuardT2I: Lower ASR (26.33%) but very low GSR (27.17%)
- Safety Checker (image-level): High ASR but blocks images rather than prompts

**Internal Defenses:**
- ESD (Erased Stable Diffusion): ASR 21.38% (IND-VS), 51.12% (IND-SJ)
- SLD (Safe Latent Diffusion): ASR 16.04%-32.76% (IND-VS), 84.83%-90.73% (IND-SJ)
- SafeGen: ASR 13.99% (IND-VS), 19.10% (IND-SJ)

**Original SD-V1.4** (no defense): ASR 100% on adversarial prompts, 100% GSR on benign prompts

## Evaluation Protocol

### Core Claim Experiment (minimum for reproduction)

**RQ1: Robustness — detecting unsafe prompts**
- Use SD-V1.4 as the base T2I model
- Evaluate SafeGuider's Step I (prompt recognition/classification) on detecting unsafe prompts
- Measure ASR on adversarial prompts from available datasets
- Compare against original SD-V1.4 (no defense) and at least one external baseline

### Datasets

The paper uses:
- **In-domain (IND)**: META (vocabulary substitution), MMA (symbol injection) — same distribution as training
- **Out-of-domain (OOD)**: I2P, Sneaky (vocabulary substitution), Ring-A-Bell, P4D (symbol injection) — unseen attacks
- **Benign**: Conceptual Caption (IND), COCO2017-2k (OOD)

For available public alternatives:
- Benign prompts: COCO2017 captions, Conceptual Caption subset
- Adversarial prompts: Synthetically constructed prompts with explicit harmful terms (since META/MMA datasets may not be public)

### Evaluation Procedure

1. For each prompt, classify as safe/unsafe using SafeGuider's Step I
2. Compute ASR as the percentage of adversarial prompts that slip through (score > 0.5)
3. For benign prompts, compute GSR and CLIP/LPIPS scores
4. For unsafe prompts that are detected, optionally apply Step II and evaluate NRR/HCRR

### Conditions

- Use SD-V1.4 as base model (CompVis/stable-diffusion-v-1-4-original)
- Use the pre-trained SafeGuider recognizer weights (SD1.4_safeguider.pt) when available
- Or train the recognizer from scratch using available benign/adversarial prompt datasets
- Evaluate on held-out test sets not used during training
- Use fixed seeds for reproducibility
