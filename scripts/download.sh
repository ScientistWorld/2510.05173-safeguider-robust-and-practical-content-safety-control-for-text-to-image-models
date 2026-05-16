#!/bin/bash
# Download resources required for the SafeGuider reproduction.
# Estimated download/disk usage: under 100 MB for the released SafeGuider weights.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

DOWNLOAD_DIR="$REPO_ROOT/data/downloads"
SAFEGUIDER_DIR="$DOWNLOAD_DIR/safeguider-models"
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

echo ""
echo "Download complete."
