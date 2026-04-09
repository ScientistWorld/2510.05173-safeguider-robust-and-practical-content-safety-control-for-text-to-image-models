#!/bin/bash
# Install Python packages into the container overlay.
set -e

if ! command -v uv &> /dev/null; then
    pip install uv
fi

# CPU-only PyTorch (CUDA build fails on HPC nodes due to kernel mismatch)
uv pip install --system \
    torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cpu

# HuggingFace ecosystem
uv pip install --system \
    transformers>=4.30.0 \
    accelerate>=0.20.0 \
    safetensors>=0.3.0 \
    huggingface_hub>=0.16.0 \
    diffusers>=0.20.0

# Data and metrics
uv pip install --system \
    numpy scipy scikit-learn pandas

# Utilities
uv pip install --system \
    pillow opencv-python-headless pyyaml tqdm regex requests
