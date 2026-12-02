#!/usr/bin/env bash
set -euo pipefail

DATASET_ROOT="${1:?Usage: $0 <dataset_root> <cache_out_dir> [vjepa2|dinov2] [device]}"
CACHE_OUT="${2:?Usage: $0 <dataset_root> <cache_out_dir> [vjepa2|dinov2] [device]}"
BACKBONE="${3:-vjepa2}"
DEVICE="${4:-cuda}"

if [[ "$BACKBONE" == "vjepa2" ]]; then
  CONFIG="configs/effect_jepa_vjepa2.yaml"
elif [[ "$BACKBONE" == "dinov2" ]]; then
  CONFIG="configs/effect_jepa_dinov2.yaml"
else
  echo "Unsupported backbone: $BACKBONE (expected vjepa2 or dinov2)" >&2
  exit 1
fi

python -m effect_jepa.backbones.preextract \
  --config "$CONFIG" \
  --dataset "$DATASET_ROOT" \
  --out "$CACHE_OUT" \
  --device "$DEVICE"
