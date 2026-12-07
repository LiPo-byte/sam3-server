#!/bin/bash
# Download JoyCaption watermark weights (OWLv2 classifier + YOLO11x) and the OWLv2 config into a host directory.
# Build first: docker compose build
# Usage: ./scripts/download_model.sh [target_dir]   (default: /data/models/joycaption-wm)

set -eu

MODEL_DIR="${1:-/data/models/joycaption-wm}"
IMAGE="${JW_IMAGE:-joycaption-wm-api:latest}"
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
from huggingface_hub import hf_hub_download

for name in ("far5y1y5-8000.pt", "yolo11x-train28-best.pt"):
    path = hf_hub_download(
        repo_id="fancyfeast/joycaption-watermark-detection",
        repo_type="space",
        filename=name,
        local_dir="/out",
    )
    print("saved", path)

path = hf_hub_download(
    repo_id="google/owlv2-base-patch16-ensemble",
    filename="config.json",
    local_dir="/out/owlv2",
)
print("saved", path)
PY

docker run --rm \
    -v "$MODEL_DIR":/out \
    --entrypoint sh \
    "$IMAGE" -c "chown -R $(id -u):$(id -g) /out"

ls -lhR "$MODEL_DIR"
