#!/usr/bin/env bash
# Usage: bash scripts/download_model.sh [target_dir]
set -euo pipefail

MODEL_DIR="${1:-${DEPTH_MODEL_DIR:-/data/models/depth-anything-v2}}"
MODEL_REVISION=5426e4f0f36572d16453bbda7a8389317b1bef99
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
MODEL_URL="${HF_ENDPOINT%/}/depth-anything/Depth-Anything-V2-Small-hf/resolve/${MODEL_REVISION}"
ATTEMPTS="${DOWNLOAD_ATTEMPTS:-10}"

mkdir -p "$MODEL_DIR"

for name in config.json preprocessor_config.json model.safetensors; do
    target="$MODEL_DIR/$name"
    if [[ -s "$target" ]]; then
        printf '%s already exists, skip\n' "$target"
        continue
    fi

    # Keep the .part file between runs so an interrupted download resumes.
    part="${target}.part"
    for ((attempt = 1; attempt <= ATTEMPTS; attempt++)); do
        if curl --fail --location --http1.1 --continue-at - --output "$part" "${MODEL_URL}/${name}"; then
            break
        fi
        if ((attempt == ATTEMPTS)); then
            printf 'failed to download %s after %d attempts; rerun to resume\n' "$name" "$ATTEMPTS" >&2
            exit 1
        fi
        printf 'download interrupted, resuming (%d/%d)...\n' "$attempt" "$ATTEMPTS" >&2
        sleep 3
    done
    test -s "$part"
    chmod 0644 "$part"
    mv -f -- "$part" "$target"
done
