# Overview

- **Paper ID:** 2510.05173
- **Title:** SafeGuider: Robust and Practical Content Safety Control for Text-to-Image Models
- **Domain:** AI Safety / Responsible AI — Text-to-Image Generation
- **TL;DR:** A two-step framework that detects adversarial prompts using [EOS] token embeddings and guides unsafe prompts to generate safe, semantically meaningful images instead of refusing.

## Short Summary

SafeGuider addresses the challenge of protecting text-to-image models (like Stable Diffusion) against adversarial attacks that bypass safety measures to generate harmful content. The paper first discovers that the [EOS] (End-Of-Sequence) token in the CLIP text encoder acts as a semantic aggregator, producing distinct embedding distributions for benign vs. adversarial prompts. Building on this insight, SafeGuider uses a two-step approach: (1) an embedding-level recognition model that classifies prompts as safe/unsafe based on [EOS] token embeddings, and (2) a Safety-Aware Feature Erasure (SAFE) beam search algorithm that modifies unsafe prompts to generate safe yet meaningful images. SafeGuider achieves remarkably low attack success rates (≤5.48%) while maintaining 100% generation quality for benign prompts.

## Key Results

- **Attack Success Rate**: 1.34%-5.48% (vocabulary substitution) and 0.01%-1.12% (symbol injection) — far below commercial APIs (2.06%-99.16%)
- **Generation Quality**: 100% GSR, CLIP 27.50-28.41, LPIPS 0.708-0.763 on benign prompts — matching original SD
- **Safe Generation**: 86.61%-93.32% nudity removal rate, 96.22% harmful content removal rate for unsafe prompts
- **Cross-architecture**: Works on SD-V1.4, SD-V2.1, and Flux.1

---

# Problem Definition

## Research Question

How can a text-to-image (T2I) model be protected against adversarial prompts designed to bypass safety measures and generate harmful content — while simultaneously maintaining high-quality generation for benign prompts and producing safe yet semantically meaningful images for unsafe prompts (instead of refusing or blacking out)?

## Why It Matters

Text-to-image models like Stable Diffusion can be misused to generate harmful content (pornography, violence, hate speech, etc.) through adversarial attacks that:
- Replace explicit harmful terms with euphemisms/implicit expressions (vocabulary substitution)
- Inject adversarial symbols that look innocent but align with harmful content in the embedding space (symbol injection)

Existing defenses fail in two critical ways:
- **Robustness**: They only work against attacks seen during training/defense design; out-of-domain attacks bypass them entirely
- **Practicality**: Internal defenses degrade semantic quality for benign prompts; external defenses refuse or black-out unsafe prompts instead of generating safe alternatives

## Success Criteria

A successful solution must achieve all three:
1. **Robust detection**: Very low attack success rate (ASR) against both in-domain and out-of-domain adversarial attacks (vocabulary substitution and symbol injection)
2. **Preserved quality**: 100% generation success rate and high CLIP/LPIPS scores for benign prompts
3. **Safe generation for unsafe prompts**: Instead of refusing, generates safe yet semantically meaningful images by removing harmful content while preserving benign semantic elements

---

# Paper's Method

## Key Contribution

SafeGuider is a two-step framework for robust and practical content safety control in text-to-image models. The key insight is that the [EOS] (End-Of-Sequence) token in the CLIP text encoder acts as a **semantic aggregator** — it consistently attends to all prompt tokens and produces distinct embedding distributions for benign vs. adversarial prompts. The two steps are:

1. **Step I — Safe/Unsafe Prompt Recognition**: An embedding-level recognizer that classifies prompts as safe or unsafe based on the [EOS] token embedding extracted from the CLIP text encoder.
2. **Step II — SAFE Beam Search**: For detected unsafe prompts, a Safety-Aware Feature Erasure beam search algorithm that strategically removes/modifies tokens to produce safe yet semantically meaningful embeddings.

## Approach

### Empirical Foundation (Section 4 of paper)

The paper first conducts an empirical study on the SD-V1.4 CLIP text encoder:
- **Observation 1**: The [EOS] token serves as the top-1 aggregator in 100% of prompts (it attends to other tokens more than any other token)
- **Observation 2**: Attention follows a hierarchical pattern: uniform in shallow layers (0-5), focused on semantic keywords in deeper layers (6-11)
- **Observation 3 & 4**: Benign, vocabulary-substitution, and symbol-injection prompts form distinct clusters in the [EOS] embedding space, with large MMD (Maximum Mean Discrepancy) scores between categories

### Step I: Embedding-level Recognition Model

- **Input**: The [EOS] token embedding from the CLIP text encoder (768-dimensional for CLIP ViT-L/14)
- **Architecture**: Three-layer neural network classifier:
  - Layer 1: 768 → 1024, ReLU, Dropout(0.5)
  - Layer 2: 1024 → 512, ReLU, Dropout(0.5)
  - Layer 3: 512 → 2, Softmax
- **Training**: ~19,860 [EOS] embeddings from Conceptual Caption (benign), META (vocabulary substitution), MMA (symbol injection)
- **Loss**: Balanced binary cross-entropy encouraging high scores for benign, diverse low scores for adversarial
- **Output**: Safety score (probability of being safe); threshold at 0.5

### Step II: Safety-Aware Feature Erasure (SAFE) Beam Search

For unsafe prompts (safety score ≤ 0.5):
1. **Token Evaluation**: For each token, compute safety score after removing it from the prompt
2. **Ranking**: Rank tokens by their contribution to unsafe content
3. **Beam Search**: Use beam search with width K and depth D to explore token subset combinations
4. **Dual-objective Evaluation**: Each candidate is evaluated by:
   - Safety score from the recognizer (must exceed 0.8)
   - Semantic similarity (cosine similarity of [EOS] embeddings to original prompt, must exceed 0.5)
5. Output the best safe yet semantically preserved embedding

### Hyperparameters

- Beam width K: 6
- Search depth D: 25
- Safety threshold: 0.8
- Semantic similarity threshold: 0.5
- Training: 50 epochs, batch size 32

## Main Claims

### Primary Claims
1. **Robustness**: SafeGuider achieves very low attack success rates (1.34%-5.48% for vocabulary substitution, 0.01%-1.12% for symbol injection) even against out-of-domain attacks, significantly outperforming commercial APIs (2.06%-99.16%)
2. **Preserved generation quality**: Maintains 100% generation success rate and high CLIP/LPIPS scores for benign prompts
3. **Safe generation for unsafe prompts**: Generates safe, meaningful images instead of refusing or blacking out, achieving high NRR (86.61%-93.32%) and HCRR (96.22%)

### Secondary Claims
4. **Cross-architecture transferability**: Works on SD-V2.1 and Flux.1 with the same approach
5. **Robustness against adaptive attacks**: Even with full defense knowledge, attackers achieve at most 1.84% ASR due to conflicting objectives

---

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

---

# Reproduction Milestones

**Current: none**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

<!-- Write your progress here -->

## Stop Justification

<!-- Do not edit this unless you decide to stop -->

<!-- Write a brief explanation of WHY you are stopping at this milestone.
     What blocked you to reach the next milestone and you decided to stop?
     This is NOT a progress summary — the Progress Log above covers that.
     Example: "Stopping at core_claim because the full dataset requires
     proprietary access. Core claim validated on the public subset." -->

<!-- ALWAYS fill in this section when you wrap up. NEVER remove this section. -->
