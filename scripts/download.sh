#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Estimated total download size: ~10 GB
# Estimated disk usage after extraction: ~12 GB
#
# Resources are downloaded to data/downloads/ for portability.
# On a fresh clone, download.sh fetches them fresh.

set -e

cd "$(dirname "$0")/.."

echo "=== SafeGuider Download Script ==="

# Canonical download directory (used by all committed code)
DATA_DL="/home/user/data/downloads"
mkdir -p "$DATA_DL"

# 1. CLIP ViT-L/14 text encoder
# Download from HuggingFace Hub to data/downloads/.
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

# 2. Stable Diffusion v1.4 in diffusers format
# Download from HuggingFace Hub. method/generation_eval.py expects this
# directory layout rather than the original .ckpt file.
SD_LINK="$DATA_DL/stable-diffusion-v1-4"
if [ -L "$SD_LINK" ] || [ -d "$SD_LINK" ]; then
    echo "SD v1.4 already available at $SD_LINK"
else
    echo "Downloading Stable Diffusion v1.4 diffusers snapshot..."
    python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='CompVis/stable-diffusion-v1-4',
    local_dir='$SD_LINK',
    allow_patterns=[
        'model_index.json',
        'feature_extractor/*',
        'scheduler/*',
        'tokenizer/*',
        'text_encoder/config.json',
        'text_encoder/model.safetensors',
        'unet/config.json',
        'unet/diffusion_pytorch_model.safetensors',
        'vae/config.json',
        'vae/diffusion_pytorch_model.safetensors',
        'safety_checker/config.json',
        'safety_checker/model.safetensors',
    ],
)
" && echo "SD v1.4 downloaded to $SD_LINK"
fi

# 3. SafeGuider pre-trained recognizer weights
# Download from the official SafeGuider repository. These files are ignored
# by git, so a fresh clone must fetch them before running the method.
MODEL_DIR="/home/user/method/Models"
mkdir -p "$MODEL_DIR"
download_weight() {
    local name="$1"
    local dest="$MODEL_DIR/$name"
    local url="https://raw.githubusercontent.com/pgqihere/SafeGuider/main/Models/$name"
    if [ -f "$dest" ]; then
        echo "$name already available at $dest"
    else
        echo "Downloading $name..."
        wget -q -O "$dest" "$url"
    fi
}
download_weight "SD1.4_safeguider.pt"
download_weight "SD2.1_safeguider.pt"
download_weight "Flux_safeguider.pt"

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
