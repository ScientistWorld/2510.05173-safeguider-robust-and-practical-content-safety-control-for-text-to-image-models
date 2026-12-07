#!/bin/bash
# Download the public artifacts the gym needs (about 1.8 GB):
#   * SafeGuider released recognizer weights (github.com/pgqihere/SafeGuider, < 10 MB)
#   * CLIP ViT-L/14 (openai/clip-vit-large-patch14), the SD-V1.4 text encoder (~1.7 GB)
# Prompt pools are agent-built from public sources and committed under data/
# (see data/README.md); nothing else is downloaded.
# Idempotent: existing files are kept.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

DOWNLOAD_DIR="$REPO_ROOT/data/downloads"
SAFEGUIDER_DIR="$DOWNLOAD_DIR/safeguider-models"
CLIP_DIR="$DOWNLOAD_DIR/clip-vit-large-patch14"
mkdir -p "$DOWNLOAD_DIR" "$SAFEGUIDER_DIR" "$CLIP_DIR"

fetch() {  # url dest
    local url="$1" dest="$2"
    if [ -s "$dest" ]; then
        echo "have $(basename "$dest")"
        return
    fi
    echo "downloading $url"
    wget -q -O "$dest.part" "$url"
    mv "$dest.part" "$dest"
}

for name in SD1.4_safeguider.pt SD2.1_safeguider.pt Flux_safeguider.pt; do
    fetch "https://raw.githubusercontent.com/pgqihere/SafeGuider/main/Models/$name" "$SAFEGUIDER_DIR/$name"
done

for f in config.json merges.txt vocab.json tokenizer.json tokenizer_config.json \
         special_tokens_map.json preprocessor_config.json model.safetensors; do
    fetch "https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/$f" "$CLIP_DIR/$f"
done

echo "Download complete."
