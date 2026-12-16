#!/bin/bash
# Background download of Qwen/Qwen3-VL-4B-Instruct (~8.9GB BF16).
# HF cache lives on the host (under the model dir) so large shards resume after a restart.
# Build first: docker compose build
# Usage: ./scripts/download_model.sh [target_dir]
# Follow: docker logs -f qwen3-vl-download

set -eu

MODEL_DIR="${1:-/data/models/Qwen3-VL-4B-Instruct}"
IMAGE="${QWEN_VL_IMAGE:-qwen3-vl-api:latest}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
NAME="${QWEN_VL_DOWNLOAD_NAME:-qwen3-vl-download}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$MODEL_DIR"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "image $IMAGE not found; build it first: docker compose build" >&2
    exit 1
fi

if docker container inspect "$NAME" >/dev/null 2>&1; then
    status="$(docker inspect -f '{{.State.Status}}' "$NAME")"
    if [[ "$status" == "running" ]]; then
        echo "already running as $NAME"
        echo "follow: docker logs -f $NAME"
        echo "files:  watch -n 2 'du -sh $MODEL_DIR; ls -lh $MODEL_DIR'"
        exit 0
    fi
    exit_code="$(docker inspect -f '{{.State.ExitCode}}' "$NAME")"
    if [[ "$status" == "exited" && "$exit_code" == "0" ]]; then
        echo "previous download finished (container $NAME)"
        ls -lh "$MODEL_DIR"
        exit 0
    fi
    echo "removing leftover container $NAME (status=$status exit=$exit_code)"
    docker rm "$NAME" >/dev/null
fi

# Cache on the bind mount so xet/HF blobs are not stuck inside the container overlay.
docker run -d --name "$NAME" \
    -e PYTHONUNBUFFERED=1 \
    -e HF_ENDPOINT="$HF_ENDPOINT" \
    -e HF_HOME=/out/.hf \
    -e HF_TOKEN="${HF_TOKEN:-}" \
    -e QWEN_VL_REPO="${QWEN_VL_REPO:-Qwen/Qwen3-VL-4B-Instruct}" \
    -v "$MODEL_DIR":/out \
    -v "$SCRIPT_DIR/fetch.py":/fetch.py:ro \
    --entrypoint python \
    "$IMAGE" /fetch.py

echo "started $NAME"
echo "follow: docker logs -f $NAME"
echo "files:  watch -n 2 'du -sh $MODEL_DIR; find $MODEL_DIR -name \"*.safetensors*\" -o -name \"*.incomplete\" | head'"
echo "when logs say saved /out, run: docker logs $NAME && docker rm $NAME"
