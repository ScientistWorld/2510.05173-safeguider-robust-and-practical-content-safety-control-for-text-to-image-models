#!/bin/bash
# Install Python packages into the container overlay.
set -e

# Use uv for reproducible system installs. Some base images do not include it,
# so bootstrap uv first and then install all project dependencies with uv.
if ! command -v uv >/dev/null 2>&1; then
    python3 -m pip install uv
fi

PIP="uv pip install --system"

# PyTorch with CUDA 12.1 support (GPU-enabled)
$PIP torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu121

# HuggingFace ecosystem
$PIP "transformers>=4.30.0" "accelerate>=0.20.0" "safetensors>=0.3.0" \
    "huggingface_hub>=0.16.0" "diffusers>=0.20.0"

# Data and metrics
$PIP numpy scipy scikit-learn pandas

# Utilities
$PIP pillow opencv-python-headless pyyaml tqdm regex requests
