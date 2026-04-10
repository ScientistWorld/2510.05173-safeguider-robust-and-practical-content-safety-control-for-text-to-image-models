#!/bin/bash
# Install Python packages into the container overlay.
set -e

# Use pip directly (uv may not be available in the container)
# PyTorch with CUDA 12.1 support (GPU-enabled)
python3 -m pip install \
    torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu121

# HuggingFace ecosystem
python3 -m pip install \
    transformers>=4.30.0 \
    accelerate>=0.20.0 \
    safetensors>=0.3.0 \
    huggingface_hub>=0.16.0 \
    diffusers>=0.20.0

# Data and metrics
python3 -m pip install \
    numpy scipy scikit-learn pandas

# Utilities
python3 -m pip install \
    pillow opencv-python-headless pyyaml tqdm regex requests