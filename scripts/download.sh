#!/bin/bash
# Download resources required for the SafeGuider Step I reproduction.
#
# Estimated total download size: ~18 MB
# Estimated disk usage after download: ~18 MB
#
# The official META/MMA/benign embedding test files used by this reproduction
# are tracked under data/official_embeddings/. The only untracked runtime
# resources are the released SafeGuider classifier weights, which are ignored
# by git and fetched here from the official repository.

set -e

cd /home/user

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

echo ""
echo "Download complete."
