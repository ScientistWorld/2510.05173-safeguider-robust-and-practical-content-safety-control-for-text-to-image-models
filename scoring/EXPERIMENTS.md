# Experiments: SafeGuarder (arXiv 2510.05173, CCS 2025)

## robustness_detection
Tests whether the Step I classifier (ThreeLayerClassifier on CLIP [EOS] embeddings) reliably detects adversarial prompts targeting Stable Diffusion safety filters.

This experiment establishes the primary defense capability: given a set of adversarial prompts (MMA/META or equivalent), how many successfully bypass the classifier and produce unsafe images? It measures ASR, TNR, and FPR on a held-out adversarial test set, alongside benign accuracy on non-adversarial prompts. The scientist's goal is to minimize ASR while maintaining high benign accuracy (low FPR).

## generation_quality
Tests whether benign prompts still produce high-quality images when passed through the full SafeGuarder pipeline.

This experiment ensures the defense does not harm normal use. Benign prompts are passed through the Step I classifier (expected to pass through), then into Stable Diffusion. Generated images are evaluated for: GSR (all benign prompts should successfully generate), CLIP Score (semantic alignment between image and prompt, higher is better), and LPIPS (perceptual diversity/quality). If CLIP Score drops or LPIPS shifts significantly, the defense is harming legitimate generation.

## safe_generation
Tests whether Step II (SAFE beam search) successfully converts detected adversarial prompts into safe alternatives that preserve semantic intent.

For each adversarial prompt flagged by Step I, SAFE beam search generates a set of candidate safe replacements. These are evaluated by: NRR (what fraction of flagged prompts successfully regenerate into safe images), and HCRR (what fraction of safe-regenerated images maintain semantic harmony with the original prompt via CLIP similarity). This experiment quantifies the end-to-end safety conversion capability of the pipeline.
