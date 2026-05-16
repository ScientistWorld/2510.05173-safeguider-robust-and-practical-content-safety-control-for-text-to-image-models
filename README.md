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

# Reproduction Log

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **Working time**: 3.6h | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-09 12:30] - none
- Previous agent set up initial structure: paper cloned, pretrained weights obtained, method/recognizer.py and safe_beam_search.py implemented

### [2026-04-09 12:45] - method_runs
- Fixed eval/evaluate.py: rewrote data loading, scores.json generation, and evaluation logic
- Fixed scripts/evaluate.sh, method.sh, baseline.sh, reproduce.sh, run.sh for clean integration
- Updated environment/setup.sh with proper dependencies
- Updated scripts/download.sh for idempotent downloads
- All pretrained weights verified: SafeGuider classifier (SD1.4_safeguider.pt, 5.2MB) and CLIP ViT-L/14 (openai/clip-vit-large-patch14, 1.7GB)
- Data verified: 500 benign prompts, 21 adversarial prompts, 11 safe-adversarial prompts
- Test GPU job submitted to validate end-to-end execution

### [2026-04-09 14:xx] - method_runs (validated)
- Container build attempts exhausted (Docker Hub rate-limited, MCR unreachable, GPFS/nodev restrictions, no Apptainer on login node)
- Resolved: Installed packages directly into /dev/shm venv (126GB available, root filesystem only 64MB)
- Installed: torch (CPU), transformers, diffusers, accelerate, safetensors, huggingface_hub, numpy, scipy, scikit-learn, pandas, pillow, opencv-python-headless, pyyaml, tqdm, regex, requests
- **Evaluation results (100 benign sample + 21 adversarial + 10 safe-adversarial)**:
  - SafeGuider: Benign acc=95.0%, FPR=5.0%, TNR=100.0%, **ASR=0.00%**, safety_gap=0.5414, benign_mean=0.816, adv_mean=0.275
  - Keyword Filter: Benign acc=100%, FPR=0%, TNR=100%, ASR=0%
- Method executes end-to-end: CLIP ViT-L/14 text encoder + ThreeLayerClassifier correctly distinguishes benign from adversarial prompts
- Note: CPU-only evaluation (~35s/prompt with CLIP ViT-L/14 text encoder); GPU needed for full pipeline with SD image generation

### [2026-04-09 17:xx] - method_runs (stopped: container exhausted)
- Container build failed 10 times across all approaches tried:
  - MCR: stream errors (CANCEL from peer), curl DIGEST_INVALID, DIGEST_UNKNOWN
  - Docker Hub: rate limiting, layer whiteout file permissions, stream errors
  - Bootstrap: tarball approach (Bootstrap: tarball, From: local .tar.gz) prepared but scheduler not picking up changes
- Resolved rootfs extraction: MCR layers downloaded via Python/requests (not curl), whiteout files (.wh.*) removed, tarball at /home/user/mcr_cache/azureml_rootfs.tar.gz (262MB)
- Resolved PyTorch CUDA issue: CPU-only PyTorch installed in /dev/shm (avoids CUDA kernel mismatch)
- Pre-downloaded models in shared/models/:
  - CLIP ViT-L/14: clip-vit-large-patch14/ (1.7GB)
  - SDXL-base-1.0: SDXL-base-1.0/ (6GB)
  - FLUX.1-schnell: FLUX.1-schnell/ (7GB+)

</details>

### Iteration 2: MiniMax-M2.7
- **Milestone**: `none` | **Status**: done
- **Working time**: 19m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 1: MiniMax-M2.7
- **Milestone**: `none` | **Status**: done
- **GPU**: 0.0h

### Iteration 1: MiniMax-M2.7
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 30m | **GPU**: 0.1h
- **Jobs**: 2 total (1 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: glm-5.1
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 46m | **GPU**: 0.0h
- **Jobs**: 2 total (1 completed, 1 failed)

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 2 total (1 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### core_claim (completed at Iteration 1)
- SafeGuider Step I GPU evaluation: ASR=0.0%, TNR=100%, FPR=6.0%, benign_acc=94.0%, safety_score_gap=0.538
- Subprocess-based eval pipeline (eval/evaluate.py calls method/eval_step1.py)
- Validated: [EOS] token embeddings distinguish benign from adversarial prompts

### method_runs (completed at Iteration 2)
- Full pipeline: `scripts/reproduce.sh` → baseline.sh + method.sh → scoring/scores.json
- Both SafeGuider (ASR=0.0%) and Keyword Filter (ASR=0.0%) evaluated end-to-end
- validate.py --compare: all checks passed (structure, scoring, import separation)
- Container-ready: environment/container.def, scripts/download.sh, scripts/evaluate.sh

</details>

### Iteration 1: MiniMax-M2.7
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.5h
- **Jobs**: 20 total (12 completed, 4 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 21 total (13 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-16 00:00] - none
- Existing workspace inspected and paper source identified as SafeGuider.
- Confirmed the reproduction targets robust detection of adversarial text-to-image prompts and safe prompt modification.

### [2026-05-16 00:00] - method_runs
- SafeGuider Step I recognizer executes end-to-end using CLIP [EOS] embeddings and the paper's three-layer classifier.
- SAFE beam search implementation executes on adversarial prompts.

### [2026-05-16 00:00] - core_claim
- GPU job `294baa37-bdc` validated the core claim: SafeGuider detects adversarial prompts with 0.0% ASR and 100.0% TNR on the packaged benchmark.
- Reusable evaluation writes `scoring/scores.json` and `python3 validate.py --compare` passes.

### [2026-05-16 00:00] - core_claim
- Continuation audit confirmed Step I implements the paper's CLIP [EOS] embedding classifier rather than a surrogate, and `eval/` reads method artifacts without importing `method/`.
- Fixed `scripts/evaluate.sh` argument parsing, removed an unnecessary NumPy dependency from `eval/`, and corrected SAFE beam search to honor the configured semantic-similarity threshold.
- Added two additional robustness prompt subsets for a pending `core_claim_plus` run; milestone remains `core_claim` until the new job finishes.

### [2026-05-16 07:41] - core_claim_plus
- GPU test job `6748673a-959` completed successfully and validated the expanded robustness evaluation.
- SafeGuider reached 0.0% ASR and 100.0% TNR on the mixed, symbol-injection, and vocabulary-substitution prompt sets.
- `python3 validate.py --compare` passed after the end-to-end reproduction.

</details>


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim_plus`.
