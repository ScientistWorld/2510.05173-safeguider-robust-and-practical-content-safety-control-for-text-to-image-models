#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Estimated total download size: ~12 GB
# Estimated disk usage after extraction: ~15 GB
#
# During reproduction, prefer downloading to shared directories
# (shared/datasets/, shared/models/) so other papers can reuse them.
# For paper-specific data, download to workspace data/ and checkpoints/.

set -e

cd "$(dirname "$0")/.."

echo "=== SafeGuider Download Script ==="

# 1. Stable Diffusion v1.4 checkpoint
SD_DIR="/home/user/hf_cache/SD1.4"
if [ ! -f "$SD_DIR/sd-v1-4-full-ema.ckpt" ]; then
    echo "Downloading Stable Diffusion v1.4..."
    huggingface-cli download CompVis/stable-diffusion-v-1-4-original \
        --local-dir "$SD_DIR"
else
    echo "SD v1.4 already downloaded (found $SD_DIR/sd-v1-4-full-ema.ckpt)"
fi

# 2. CLIP ViT-L/14 text encoder (already in shared/models/)
CLIP_DIR="/home/user/shared/models/clip-vit-large-patch14"
if [ -f "$CLIP_DIR/pytorch_model.bin" ]; then
    echo "CLIP ViT-L/14 already available at $CLIP_DIR"
else
    echo "Downloading CLIP ViT-L/14..."
    huggingface-cli download openai/clip-vit-large-patch14 \
        --local-dir "$CLIP_DIR"
fi

# 3. SafeGuider pre-trained recognizer weights
# Already in /home/user/method/Models/ from the cloned repo

# 4. Download COCO2017 validation captions for benign prompts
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
echo "SD checkpoint: $SD_DIR"
echo "CLIP model: $CLIP_DIR"
echo "SafeGuider models: /home/user/method/Models/"
echo "Data: $COCO_DIR"
