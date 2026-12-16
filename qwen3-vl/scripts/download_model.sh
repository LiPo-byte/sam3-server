#!/bin/bash
# Background download of Qwen/Qwen3-VL-4B-Instruct (~8.9GB BF16) from ModelScope.
# Runs modelscope inside a throwaway container, so nothing is installed on the host.
# Rerun after an interruption; modelscope skips files that are already complete.
# Usage: ./scripts/download_model.sh [target_dir]   (default: /data/models/Qwen3-VL-4B-Instruct)
# Follow: docker logs -f qwen3-vl-download

set -eu

MODEL_DIR="${1:-/data/models/Qwen3-VL-4B-Instruct}"
MODEL_ID="${QWEN_VL_MODEL_ID:-Qwen/Qwen3-VL-4B-Instruct}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
NAME="${QWEN_VL_DOWNLOAD_NAME:-qwen3-vl-download}"

mkdir -p "$MODEL_DIR"

if docker container inspect "$NAME" >/dev/null 2>&1; then
    status="$(docker inspect -f '{{.State.Status}}' "$NAME")"
    if [[ "$status" == "running" ]]; then
        echo "already running as $NAME"
        echo "follow: docker logs -f $NAME"
        exit 0
    fi
    echo "removing previous container $NAME (status=$status)"
    docker rm "$NAME" >/dev/null
fi

docker run -d --name "$NAME" \
    -v "$MODEL_DIR":/out \
    python:3.12-slim \
    sh -c "echo '[1/2] installing modelscope ...' \
        && pip install -q --progress-bar off modelscope -i $PIP_INDEX_URL \
        && echo '[2/2] downloading $MODEL_ID (~8.9GB) ...' \
        && modelscope download --model $MODEL_ID --local_dir /out --exclude '*.md' '.gitattributes' \
        && chown -R $(id -u):$(id -g) /out \
        && echo DOWNLOAD_DONE"

echo "started $NAME"
echo "follow:   docker logs -f $NAME"
echo "progress: docker stats --no-stream $NAME   (NET I/O should keep growing)"
echo "done when logs end with DOWNLOAD_DONE, then: docker rm $NAME"
