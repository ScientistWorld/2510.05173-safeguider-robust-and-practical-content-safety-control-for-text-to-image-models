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
