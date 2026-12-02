#!/usr/bin/env bash
set -euo pipefail

TRAIN_DATASET="${1:?Usage: $0 <train_dataset_root> <train_feat_cache> [run_root] [device]}"
TRAIN_CACHE="${2:?Usage: $0 <train_dataset_root> <train_feat_cache> [run_root] [device]}"
RUN_ROOT="${3:-runs/pilot_v1}"
DEVICE="${4:-cuda}"

CONFIGS=(
  "configs/ablations/single_branch_jepa.yaml"
  "configs/effect_jepa_vjepa2.yaml"
  "configs/ablations/camera_frame_jepa.yaml"
  "configs/ablations/monolithic_predictor.yaml"
  "configs/ablations/protocol_b_abduction.yaml"
)

for cfg in "${CONFIGS[@]}"; do
  name="$(basename "$cfg" .yaml)"
  exp_dir="${RUN_ROOT}/${name}"
  echo "=== [Stage 1] Training ${name} ==="
  python -m effect_jepa.train.train_jepa \
    --config "$cfg" \
    --dataset "$TRAIN_DATASET" \
    --feature-cache "$TRAIN_CACHE" \
    --out "$exp_dir" \
    --device "$DEVICE"

  echo "=== [Stage 2] Training Frozen Readout for ${name} ==="
  python -m effect_jepa.train.train_readout \
    --config "$cfg" \
    --jepa-ckpt "${exp_dir}/best.pt" \
    --dataset "$TRAIN_DATASET" \
    --feature-cache "$TRAIN_CACHE" \
    --out "${exp_dir}/readout" \
    --device "$DEVICE"
done
