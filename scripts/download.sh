#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Estimated total download size: ~5 GB (most already available)
# Estimated disk usage after extraction: ~8 GB
#
# Resources are downloaded to data/downloads/ for portability.
# On this machine, symlinks point to existing shared/ resources.
# On a fresh clone, download.sh fetches them fresh.

set -e

cd "$(dirname "$0")/.."

echo "=== SafeGuider Download Script ==="

# Canonical download directory (used by all committed code)
DATA_DL="/home/user/data/downloads"
mkdir -p "$DATA_DL"

# 1. CLIP ViT-L/14 text encoder
# Already available via symlink in data/downloads/ on this machine.
# On fresh clone: download from HuggingFace Hub to data/downloads/.
CLIP_LINK="$DATA_DL/clip-vit-large-patch14"
if [ -L "$CLIP_LINK" ] || [ -d "$CLIP_LINK" ]; then
    echo "CLIP ViT-L/14 already available at $CLIP_LINK"
else
    echo "Downloading CLIP ViT-L/14..."
    python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='openai/clip-vit-large-patch14', local_dir='$CLIP_LINK')
" && echo "CLIP ViT-L/14 downloaded to $CLIP_LINK"
fi

# 2. Stable Diffusion v1.4 checkpoint
# On this machine: symlink to method/stable-diffusion-v1-4
# On fresh clone: download from HuggingFace Hub
SD_LINK="$DATA_DL/stable-diffusion-v1-4"
if [ -L "$SD_LINK" ] || [ -d "$SD_LINK" ]; then
    echo "SD v1.4 already available at $SD_LINK"
else
    echo "Downloading Stable Diffusion v1.4..."
    python3 -c "
from huggingface_hub import hf_hub_download, snapshot_download
snapshot_download(repo_id='CompVis/stable-diffusion-v-1-4-original', local_dir='$SD_LINK', allow_patterns=['sd-v1-4-full-ema.ckpt'])
" && echo "SD v1.4 downloaded to $SD_LINK"
fi

# 3. SafeGuider pre-trained recognizer weights
# These should already be in method/Models/ (committed to git)
if [ -f "/home/user/method/Models/SD1.4_safeguider.pt" ]; then
    echo "SafeGuider recognizer weights already available at method/Models/"
else
    echo "ERROR: SafeGuider recognizer weights not found at method/Models/"
    echo "Please ensure method/Models/SD1.4_safeguider.pt exists."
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
echo "CLIP model: $CLIP_LINK"
echo "SD v1.4: $SD_LINK"
echo "SafeGuider weights: /home/user/method/Models/"
echo "Data: $COCO_DIR"
