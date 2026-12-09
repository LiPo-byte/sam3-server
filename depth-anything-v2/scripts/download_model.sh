#!/usr/bin/env bash
# Usage: bash scripts/download_model.sh [target_dir]
set -euo pipefail

MODEL_DIR="${1:-${DEPTH_MODEL_DIR:-/data/models/depth-anything-v2}}"
MODEL_REVISION=5426e4f0f36572d16453bbda7a8389317b1bef99
MODEL_URL="https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/resolve/${MODEL_REVISION}"

mkdir -p "$MODEL_DIR"
part=""
trap 'if [[ -n "$part" ]]; then rm -f -- "$part"; fi' EXIT

for name in config.json preprocessor_config.json model.safetensors; do
    target="$MODEL_DIR/$name"
    if [[ -s "$target" ]]; then
        printf '%s already exists, skip\n' "$target"
        continue
    fi

    part=$(mktemp "${target}.part.XXXXXX")
    curl --fail --location --retry 3 --output "$part" "${MODEL_URL}/${name}"
    test -s "$part"
    chmod 0644 "$part"
    mv -f -- "$part" "$target"
    part=""
done
