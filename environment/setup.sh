#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# The overlay may be recreated on container rebuilds — a venv inside
# it will be lost and all subsequent jobs will fail.
# Use: python3 -m pip install <packages>

set -e

# Install uv if not available
if ! command -v uv &> /dev/null; then
    pip install uv
fi

# Core ML dependencies
uv pip install --system \
    torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu121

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
