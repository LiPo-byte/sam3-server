#!/bin/bash
# Download the SAM ViT-L backbone into a host directory and check the Hi-SAM stroke checkpoint.
# Hi-SAM checkpoints are only published on OneDrive, so that one has to be downloaded by hand.
# Usage: ./scripts/download_model.sh [target_dir]   (default: /data/models/hisam)

set -eu

MODEL_DIR="${1:-/data/models/hisam}"
SAM_FILE="sam_vit_l_0b3195.pth"
SAM_URL="${SAM_URL:-https://dl.fbaipublicfiles.com/segment_anything/$SAM_FILE}"
CHECKPOINT="${HISAM_CHECKPOINT:-sam_tss_l_textseg.pth}"

mkdir -p "$MODEL_DIR"

if [[ -f "$MODEL_DIR/$SAM_FILE" ]]; then
    echo "[1/2] $SAM_FILE already exists, skip"
else
    echo "[1/2] downloading $SAM_FILE (~1.2GB) ..."
    curl -fL --retry 3 -C - -o "$MODEL_DIR/$SAM_FILE.part" "$SAM_URL"
    mv "$MODEL_DIR/$SAM_FILE.part" "$MODEL_DIR/$SAM_FILE"
fi

if [[ -f "$MODEL_DIR/$CHECKPOINT" ]]; then
    echo "[2/2] $CHECKPOINT found"
else
    cat >&2 <<EOF
[2/2] $CHECKPOINT not found in $MODEL_DIR
Download a SAM-TS-L checkpoint in a browser and save it as $MODEL_DIR/$CHECKPOINT
  SAM-TS-L TextSeg  (designed / artistic text): https://1drv.ms/u/s!AimBgYV7JjTlgco2ogP59MnXtR6bSw?e=5iq3Rt
  SAM-TS-L HierText (natural scene text):       https://1drv.ms/u/s!AimBgYV7JjTlgco4WC_2I3pMGOCcKg?e=y4XcNi
To use another file name, set HISAM_CHECKPOINT=<file name> for this script and docker compose.
EOF
fi

ls -lh "$MODEL_DIR"
