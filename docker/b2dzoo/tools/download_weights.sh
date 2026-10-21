#!/usr/bin/env bash
# Download Bench2Drive-trained weights for the closed-loop agents (run inside a b2dzoo container).
#   download_weights.sh b2dzoo     -> $CKPT_DIR: uniad_{tiny,base}_b2d.pth, vad_b2d_base.pth, resnet50-19c8e357.pth
#   download_weights.sh hydranext  -> $CKPT_DIR: hydra_next.pth, resnet50-19c8e357.pth
#                                     $CKPT_DIR/infos: train_4096_t2d_latestv2.pkl (needed to build the model,
#                                     mounted at <hydranext tree>/data/infos)
# HF_TOKEN (optional) is used when set.
set -euo pipefail
WHICH="${1:?usage: download_weights.sh b2dzoo|hydranext}"
CKPT_DIR="${CKPT_DIR:-/workspace/ckpts}"
HF=https://huggingface.co
mkdir -p "${CKPT_DIR}"

fetch () {  # repo file dest
    local url="${HF}/$1/resolve/main/$2" dest="$3"
    if [ -s "${dest}" ]; then echo "[skip] ${dest}"; return; fi
    echo "[get ] $1/$2 -> ${dest}"
    mkdir -p "$(dirname "${dest}")"
    if [ -n "${HF_TOKEN:-}" ]; then
        wget -q --show-progress --header="Authorization: Bearer ${HF_TOKEN}" -O "${dest}.part" "${url}"
    else
        wget -q --show-progress -O "${dest}.part" "${url}"
    fi
    mv "${dest}.part" "${dest}"
}

case "${WHICH}" in
    b2dzoo)
        for f in uniad_tiny_b2d.pth uniad_base_b2d.pth vad_b2d_base.pth resnet50-19c8e357.pth; do
            fetch rethinklab/Bench2DriveZoo "$f" "${CKPT_DIR}/$f"
        done ;;
    hydranext)
        fetch Zzxxxxxxxx/HydraNeXt hydra_next.pth "${CKPT_DIR}/hydra_next.pth"
        fetch rethinklab/Bench2DriveZoo resnet50-19c8e357.pth "${CKPT_DIR}/resnet50-19c8e357.pth"
        fetch Zzxxxxxxxx/HydraNeXt train_4096_t2d_latestv2.pkl "${CKPT_DIR}/infos/train_4096_t2d_latestv2.pkl" ;;
    *) echo "unknown: ${WHICH}"; exit 2 ;;
esac
ls -lh "${CKPT_DIR}" "${CKPT_DIR}/infos" 2>/dev/null || true
