#!/bin/bash
# Download ZhengPeng7/BiRefNet_dynamic into a host directory.
# The snapshot includes the custom modeling code (trust_remote_code) and model.safetensors.
# Default source is ModelScope freepik/BiRefNet_dynamic (model.safetensors sha256 identical to the HF repo);
# hf-mirror.com now 308-redirects this repo to huggingface.co, which is reset from mainland China.
# BIREFNET_SOURCE=hf uses the old Hugging Face path (build first: docker compose build).
# Usage: ./scripts/download_model.sh [target_dir]   (default: /data/models/BiRefNet_dynamic)

set -eu

MODEL_DIR="${1:-/data/models/BiRefNet_dynamic}"
SOURCE="${BIREFNET_SOURCE:-modelscope}"
MS_REPO="${BIREFNET_MS_REPO:-freepik/BiRefNet_dynamic}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
REPO="${BIREFNET_REPO:-ZhengPeng7/BiRefNet_dynamic}"
IMAGE="${BIREFNET_IMAGE:-birefnet-api:latest}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

mkdir -p "$MODEL_DIR"

if [[ "$SOURCE" == "modelscope" ]]; then
    docker run --rm \
        -v "$MODEL_DIR":/out \
        python:3.12-slim \
        sh -c "echo '[1/2] installing modelscope ...' \
            && pip install -q --progress-bar off modelscope -i $PIP_INDEX_URL \
            && echo '[2/2] downloading $MS_REPO (~445MB) ...' \
            && modelscope download --model $MS_REPO --local_dir /out \
               --include '*.py' '*.json' '*.safetensors' \
            && chown -R $(id -u):$(id -g) /out"
    ls -lh "$MODEL_DIR"
    exit 0
fi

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
