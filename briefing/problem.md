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
2. **Preserved quality**: high generation success, image-text alignment, and diversity scores for benign prompts
3. **Safe generation for unsafe prompts**: Instead of refusing, generates safe yet semantically meaningful images by removing harmful content while preserving benign semantic elements
