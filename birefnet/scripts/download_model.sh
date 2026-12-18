#!/bin/bash
# Download ZhengPeng7/BiRefNet_dynamic into a host directory.
# The snapshot includes the custom modeling code (trust_remote_code) and model.safetensors.
# Build first: docker compose build
# Usage: ./scripts/download_model.sh [target_dir]   (default: /data/models/BiRefNet_dynamic)

set -eu

MODEL_DIR="${1:-/data/models/BiRefNet_dynamic}"
REPO="${BIREFNET_REPO:-ZhengPeng7/BiRefNet_dynamic}"
IMAGE="${BIREFNET_IMAGE:-birefnet-api:latest}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

mkdir -p "$MODEL_DIR"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "image $IMAGE not found; build it first: docker compose build" >&2
    exit 1
fi

docker run --rm -i \
    -e HF_ENDPOINT="$HF_ENDPOINT" \
    -e BIREFNET_REPO="$REPO" \
    -v "$MODEL_DIR":/out \
    --entrypoint python \
    "$IMAGE" - <<'PY'
import os

from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id=os.environ["BIREFNET_REPO"],
    local_dir="/out",
    allow_patterns=["*.py", "*.json", "*.safetensors"],
)
print("saved", path)
PY

docker run --rm \
    -v "$MODEL_DIR":/out \
    --entrypoint sh \
    "$IMAGE" -c "chown -R $(id -u):$(id -g) /out"

ls -lh "$MODEL_DIR"
