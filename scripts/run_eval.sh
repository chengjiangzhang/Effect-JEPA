#!/usr/bin/env bash
set -euo pipefail

TEST_DATASET="${1:?Usage: $0 <test_dataset_root> <test_feat_cache> [run_root] [device]}"
TEST_CACHE="${2:?Usage: $0 <test_dataset_root> <test_feat_cache> [run_root] [device]}"
RUN_ROOT="${3:-runs/pilot_v1}"
DEVICE="${4:-cuda}"

EVAL_DIR="${RUN_ROOT}/test_eval"
mkdir -p "$EVAL_DIR"

# Protocol A models
for cfg in \
  configs/ablations/single_branch_jepa.yaml \
  configs/effect_jepa_vjepa2.yaml \
  configs/ablations/camera_frame_jepa.yaml \
  configs/ablations/monolithic_predictor.yaml
do
  name="$(basename "$cfg" .yaml)"
  exp_dir="${RUN_ROOT}/${name}"
  if [[ -f "${exp_dir}/best.pt" && -f "${exp_dir}/readout/readout_best.pt" ]]; then
    python -m effect_jepa.eval.evaluate \
      --config "$cfg" \
      --dataset "$TEST_DATASET" \
      --feature-cache "$TEST_CACHE" \
      --jepa-ckpt "${exp_dir}/best.pt" \
      --readout-ckpt "${exp_dir}/readout/readout_best.pt" \
      --protocol protocol_a \
      --device "$DEVICE" \
      --out "${EVAL_DIR}/${name}_protocol_a.json"
  fi
done

# Protocol B: Training-free Residual Reuse on Single-Branch JEPA (P1)
SB_DIR="${RUN_ROOT}/single_branch_jepa"
if [[ -f "${SB_DIR}/best.pt" && -f "${SB_DIR}/readout/readout_best.pt" ]]; then
  python -m effect_jepa.eval.evaluate \
    --config configs/ablations/single_branch_jepa.yaml \
    --dataset "$TEST_DATASET" \
    --feature-cache "$TEST_CACHE" \
    --jepa-ckpt "${SB_DIR}/best.pt" \
    --readout-ckpt "${SB_DIR}/readout/readout_best.pt" \
    --protocol protocol_b \
    --residual-reuse \
    --device "$DEVICE" \
    --out "${EVAL_DIR}/residual_reuse_protocol_b.json"
fi

# Protocol B: Learned Abduction Effect-JEPA (P2)
PB_DIR="${RUN_ROOT}/protocol_b_abduction"
if [[ -f "${PB_DIR}/best.pt" && -f "${PB_DIR}/readout/readout_best.pt" ]]; then
  python -m effect_jepa.eval.evaluate \
    --config configs/ablations/protocol_b_abduction.yaml \
    --dataset "$TEST_DATASET" \
    --feature-cache "$TEST_CACHE" \
    --jepa-ckpt "${PB_DIR}/best.pt" \
    --readout-ckpt "${PB_DIR}/readout/readout_best.pt" \
    --protocol protocol_b \
    --device "$DEVICE" \
    --out "${EVAL_DIR}/protocol_b_abduction.json"
fi
