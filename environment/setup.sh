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
# Use: uv pip install --system <packages>

set -e

# Core ML dependencies
uv pip install --system \
    torch==2.4.1 \
    torchvision==0.19.1 \
    torchaudio==2.4.1 \
    --index-url https://download.pytorch.org/whl/cu121

# HuggingFace ecosystem (use recent versions for compatibility)
uv pip install --system \
    transformers>=4.30.0 \
    accelerate>=0.20.0 \
    safetensors>=0.3.0 \
    huggingface_hub>=0.16.0

# Diffusers for SD pipeline
uv pip install --system \
    diffusers>=0.20.0

# Data and metrics
uv pip install --system \
    numpy>=1.24.0 \
    scipy>=1.10.0 \
    scikit-learn>=1.2.0 \
    pandas>=2.0.0

# Utilities
uv pip install --system \
    pillow>=9.0.0 \
    opencv-python-headless>=4.7.0 \
    pyyaml>=6.0 \
    tqdm>=4.65.0 \
    regex>=2023.0 \
    requests>=2.28.0
