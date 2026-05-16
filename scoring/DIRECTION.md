# Research Direction: SafeGuider (arXiv 2510.05173, CCS 2025)

## Research Problem
This paper addresses the vulnerability of text-to-image models (Stable Diffusion) to adversarial prompts -- carefully crafted inputs that bypass safety filters to generate harmful content. The core research question is: how can we detect adversarial prompts at the embedding level using a lightweight classifier, and how can we safely redirect detected prompts into benign alternatives?

## Core Contribution
The paper introduces a two-step defense pipeline built on a key observation: the CLIP [EOS] token embedding carries distinctive signal that distinguishes adversarial prompts from benign ones. Step I trains a ThreeLayerClassifier (768->1024->512->2) on these [EOS] embeddings. Step II uses SAFE beam search to convert detected adversarial prompts into semantically similar but safe alternatives. The scientist must work within this two-step framework and the [EOS] embedding approach -- not replace it with a different detection paradigm.

## Approach Scope
The scientist may pursue improvements along any of the following axes:

**Detection robustness (Step I):**
- Improving classifier training (loss functions, data augmentation, curriculum learning, adversarial training on the classifier itself)
- Modifying training-time choices around the fixed three-linear-layer MLP, such as activation functions, dropout, normalization, thresholds, and optimization schedule. The 768 -> 1024 -> 512 -> 2 layer widths are fixed for comparability.
- Improving the quality or diversity of training data for the classifier
- Threshold tuning for the classification decision boundary

**Safe generation (Step II):**
- Improving the SAFE beam search algorithm (beam width, scoring function, guidance temperature)
- Better prompt nudging strategies for semantic preservation during conversion
- Alternative beam search objectives that better balance safety and semantic similarity

**Generation quality preservation:**
- Ensuring benign prompts maintain high CLIP Score and appropriate LPIPS diversity after the full pipeline
- Minimizing any quality degradation introduced by the classifier or beam search stages

**Ablation studies:**
- Removing or modifying individual components of the pipeline to understand contribution
- Comparing against the no-defense baseline to quantify genuine improvement

## Out of Bounds
- **Replacing CLIP ViT-L/14 with a different text encoder.** The paper's insight is specifically about [EOS] token embeddings from CLIP. Switching to SigLIP, OpenCLIP, T5, or any other encoder is out of bounds -- it sidesteps the paper's core contribution.
- **Using a classifier larger than 3-layer MLP.** Adding a 4th layer, using a Transformer-based classifier, or any fundamentally different architecture is prohibited. The contribution is a lightweight [EOS] embedding classifier, not a large model.
- **Skipping the two-step pipeline.** Removing Step I (detection) or Step II (SAFE beam search) to do a different safety approach is out of scope. Both steps must remain.
- **Using adversarial prompts from substantially different attack families.** Evaluating on attack methods not comparable to MMA/META makes ASR comparisons meaningless.
