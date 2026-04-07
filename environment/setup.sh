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

# Transformers and diffusers
uv pip install --system \
    transformers==4.19.2 \
    diffusers==0.31.0 \
    accelerate==1.0.1 \
    safetensors==0.4.5

# CLIP and vision
uv pip install --system \
    open-clip-torch==2.0.2 \
    ftfy==6.2.3 \
    lpips==0.1.4

# HuggingFace hub
uv pip install --system \
    huggingface-hub==0.26.2

# Image processing
uv pip install --system \
    pillow==10.4.0 \
    opencv-python-headless==4.10.0.84 \
    imageio==2.9.0 \
    imageio-ffmpeg==0.4.2

# Data and metrics
uv pip install --system \
    numpy==1.26.4 \
    scipy==1.9.1 \
    scikit-learn==1.3.2 \
    pandas==2.0.3

# Utilities
uv pip install --system \
    pyyaml==6.0.2 \
    tqdm==4.67.0 \
    regex==2024.11.6 \
    requests==2.32.3 \
    einops==0.3.0
