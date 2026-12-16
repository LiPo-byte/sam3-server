#!/bin/bash
# Download Qwen/Qwen3-VL-4B-Instruct (~8.9GB BF16) into a host directory.
# Build first: docker compose build
# Usage: ./scripts/download_model.sh [target_dir]   (default: /data/models/Qwen3-VL-4B-Instruct)

set -eu

MODEL_DIR="${1:-/data/models/Qwen3-VL-4B-Instruct}"
IMAGE="${QWEN_VL_IMAGE:-qwen3-vl-api:latest}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

mkdir -p "$MODEL_DIR"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "image $IMAGE not found; build it first: docker compose build" >&2
    exit 1
fi

docker run --rm -i \
    -e HF_ENDPOINT="$HF_ENDPOINT" \
    -v "$MODEL_DIR":/out \
    --entrypoint python \
    "$IMAGE" - <<'PY'
from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id="Qwen/Qwen3-VL-4B-Instruct",
    local_dir="/out",
    ignore_patterns=["*.md", ".gitattributes"],
)
print("saved", path)
PY

docker run --rm \
    -v "$MODEL_DIR":/out \
    --entrypoint sh \
    "$IMAGE" -c "chown -R $(id -u):$(id -g) /out"

ls -lh "$MODEL_DIR"
