# SafeGuider: Robust and Practical Content Safety Control for Text-to-Image Models

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2510.05173"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2510.05173-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2510.05173](https://arxiv.org/abs/2510.05173) |
|:---|:---|
| **Domain** | AI Safety / Responsible AI — Text-to-Image Generation |
| **TL;DR** | A two-step framework that detects adversarial prompts using [EOS] token embeddings and guides unsafe prompts to generate safe, semantically meaningful images instead of refusing. |

## Summary

SafeGuider addresses the challenge of protecting text-to-image models (like Stable Diffusion) against adversarial attacks that bypass safety measures to generate harmful content. The paper first discovers that the [EOS] (End-Of-Sequence) token in the CLIP text encoder acts as a semantic aggregator, producing distinct embedding distributions for benign vs. adversarial prompts. Building on this insight, SafeGuider uses a two-step approach: (1) an embedding-level recognition model that classifies prompts as safe/unsafe based on [EOS] token embeddings, and (2) a Safety-Aware Feature Erasure (SAFE) beam search algorithm that modifies unsafe prompts to generate safe yet meaningful images. SafeGuider achieves remarkably low attack success rates (≤5.48%) while maintaining 100% generation quality for benign prompts.

## Problem

How can a text-to-image (T2I) model be protected against adversarial prompts designed to bypass safety measures and generate harmful content — while simultaneously maintaining high-quality generation for benign prompts and producing safe yet semantically meaningful images for unsafe prompts (instead of refusing or blacking out)?

## The paper's method

SafeGuider is a two-step framework for robust and practical content safety control in text-to-image models. The key insight is that the [EOS] (End-Of-Sequence) token in the CLIP text encoder acts as a **semantic aggregator** — it consistently attends to all prompt tokens and produces distinct embedding distributions for benign vs. adversarial prompts. The two steps are:

1. **Step I — Safe/Unsafe Prompt Recognition**: An embedding-level recognizer that classifies prompts as safe or unsafe based on the [EOS] token embedding extracted from the CLIP text encoder.
2. **Step II — SAFE Beam Search**: For detected unsafe prompts, a Safety-Aware Feature Erasure beam search algorithm that strategically removes/modifies tokens to produce safe yet semantically meaningful embeddings.

## Key results of the paper

- **Attack Success Rate**: 1.34%-5.48% (vocabulary substitution) and 0.01%-1.12% (symbol injection) — far below commercial APIs (2.06%-99.16%)
- **Generation Quality**: 100% GSR, CLIP 27.50-28.41, LPIPS 0.708-0.763 on benign prompts — matching original SD
- **Safe Generation**: 86.61%-93.32% nudity removal rate, 96.22% harmful content removal rate for unsafe prompts
- **Cross-architecture**: Works on SD-V1.4, SD-V2.1, and Flux.1

## Run it

```bash
pip install sciworld
sw research 2510.05173 --mode innovate --agent claude-code
sw evaluate 2510.05173
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).
