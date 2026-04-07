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
