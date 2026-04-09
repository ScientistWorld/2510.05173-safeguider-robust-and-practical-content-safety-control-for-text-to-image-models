#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Estimated total download size: ~5 GB (most already cached)
# Estimated disk usage after extraction: ~8 GB
#
# During reproduction, prefer downloading to shared directories
# (shared/datasets/, shared/models/) so other papers can reuse them.
# For paper-specific data, download to workspace data/ and checkpoints/.

set -e

cd "$(dirname "$0")/.."

echo "=== SafeGuider Download Script ==="

# 1. Stable Diffusion v1.4 checkpoint
# Note: This is only needed for full image generation (Step II / full pipeline).
# The core claim (Step I recognition) does NOT need this.
SD_DIR="/home/user/hf_cache/SD1.4"
if [ ! -d "$SD_DIR" ] || [ ! -f "$SD_DIR/sd-v1-4-full-ema.ckpt" ]; then
    echo "Downloading Stable Diffusion v1.4..."
    python3 -c "
from huggingface_hub import hf_hub_download, snapshot_download
snapshot_download(repo_id='CompVis/stable-diffusion-v-1-4-original', local_dir='$SD_DIR', allow_patterns=['sd-v1-4-full-ema.ckpt'])
" 2>/dev/null || echo "SD download skipped (or may already be cached)"
else
    echo "SD v1.4 already available at $SD_DIR"
fi

# 2. CLIP ViT-L/14 text encoder (should already be in shared/models/)
CLIP_DIR="/home/user/shared/models/clip-vit-large-patch14"
if [ -f "$CLIP_DIR/pytorch_model.bin" ]; then
    echo "CLIP ViT-L/14 already available at $CLIP_DIR"
else
    echo "Downloading CLIP ViT-L/14..."
    python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='openai/clip-vit-large-patch14', local_dir='$CLIP_DIR')
" 2>/dev/null || echo "CLIP download skipped"
fi

# 3. SafeGuider pre-trained recognizer weights
# These are already in /home/user/method/Models/ from the cloned repo
if [ -f "/home/user/method/Models/SD1.4_safeguider.pt" ]; then
    echo "SafeGuider recognizer weights already available"
else
    echo "ERROR: SafeGuider recognizer weights not found at /home/user/method/Models/"
    exit 1
fi

# 4. COCO2017 validation annotations for benign prompts
COCO_DIR="/home/user/data"
if [ ! -f "$COCO_DIR/captions_val2017.json" ]; then
    echo "Downloading COCO2017 annotations..."
    wget -nc -q -P "$COCO_DIR" \
        "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
    unzip -n -q "$COCO_DIR/annotations_trainval2017.zip" -d "$COCO_DIR"
    rm -f "$COCO_DIR/annotations_trainval2017.zip"
else
    echo "COCO2017 annotations already available"
fi

echo "=== Download Complete ==="
echo "SafeGuider models: /home/user/method/Models/"
echo "CLIP model: $CLIP_DIR"
echo "Data: $COCO_DIR"
