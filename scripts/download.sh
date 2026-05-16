#!/bin/bash
# Download resources required for the SafeGuider reproduction.
# Estimated download/disk usage: up to ~25 GB if all model resources are absent.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

DOWNLOAD_DIR="$REPO_ROOT/data/downloads"
SAFEGUIDER_DIR="$DOWNLOAD_DIR/safeguider-models"
CLIP_DIR="$DOWNLOAD_DIR/clip-vit-large-patch14"
SD_DIR="$DOWNLOAD_DIR/stable-diffusion-v1-4"
LEGACY_MODEL_DIR="$REPO_ROOT/method/Models"

prepare_dir() {
    local path="$1"
    if [ -L "$path" ]; then
        rm "$path"
    fi
    mkdir -p "$path"
}

prepare_dir "$DOWNLOAD_DIR"
prepare_dir "$SAFEGUIDER_DIR"
prepare_dir "$CLIP_DIR"
prepare_dir "$SD_DIR"
mkdir -p "$LEGACY_MODEL_DIR"

download_weight() {
    local name="$1"
    local dest="$SAFEGUIDER_DIR/$name"
    local url="https://raw.githubusercontent.com/pgqihere/SafeGuider/main/Models/$name"
    if [ -L "$dest" ]; then
        local resolved
        resolved="$(readlink -f "$dest" || true)"
        if [ -n "$resolved" ] && [ -f "$resolved" ]; then
            cp --remove-destination "$resolved" "$dest.tmp"
            mv "$dest.tmp" "$dest"
        else
            rm -f "$dest"
        fi
    fi
    if [ -f "$dest" ]; then
        echo "$name already available at $dest"
    else
        echo "Downloading $name..."
        wget -q -O "$dest" "$url"
    fi
    rm -f "$LEGACY_MODEL_DIR/$name"
    ln -sfn "../../data/downloads/safeguider-models/$name" "$LEGACY_MODEL_DIR/$name"
}

download_weight "SD1.4_safeguider.pt"
download_weight "SD2.1_safeguider.pt"
download_weight "Flux_safeguider.pt"

if [ -f "$CLIP_DIR/config.json" ] && [ -f "$CLIP_DIR/model.safetensors" ]; then
    echo "CLIP resources already available at $CLIP_DIR"
else
    huggingface-cli download openai/clip-vit-large-patch14 \
        --local-dir "$CLIP_DIR" \
        --include \
            config.json \
            preprocessor_config.json \
            model.safetensors \
            merges.txt \
            vocab.json \
            tokenizer.json \
            tokenizer_config.json \
            special_tokens_map.json
fi

if [ -f "$SD_DIR/model_index.json" ] && [ -f "$SD_DIR/unet/diffusion_pytorch_model.safetensors" ]; then
    echo "Stable Diffusion resources already available at $SD_DIR"
else
    huggingface-cli download CompVis/stable-diffusion-v1-4 \
        --local-dir "$SD_DIR" \
        --include \
            model_index.json \
            feature_extractor/preprocessor_config.json \
            scheduler/scheduler_config.json \
            tokenizer/merges.txt \
            tokenizer/special_tokens_map.json \
            tokenizer/tokenizer_config.json \
            tokenizer/vocab.json \
            text_encoder/config.json \
            text_encoder/model.safetensors \
            unet/config.json \
            unet/diffusion_pytorch_model.safetensors \
            vae/config.json \
            vae/diffusion_pytorch_model.safetensors \
            safety_checker/config.json \
            safety_checker/model.safetensors
fi

echo ""
echo "Download complete."
