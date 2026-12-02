#!/usr/bin/env bash
set -euo pipefail

TEST_DATASET="${1:?Usage: $0 <test_dataset_root> [train_dataset_root] [out_dir]}"
TRAIN_DATASET="${2:-}"
OUT_DIR="${3:-runs/phase0_audit}"

mkdir -p "$OUT_DIR"

if [[ -n "$TRAIN_DATASET" ]]; then
  python -m effect_jepa.data.audit_dataset \
    --dataset "$TEST_DATASET" \
    --cross-check "$TRAIN_DATASET" \
    --out "$OUT_DIR/test_audit.json"
  python -m effect_jepa.data.audit_dataset \
    --dataset "$TRAIN_DATASET" \
    --cross-check "$TEST_DATASET" \
    --out "$OUT_DIR/train_audit.json"
else
  python -m effect_jepa.data.audit_dataset \
    --dataset "$TEST_DATASET" \
    --out "$OUT_DIR/test_audit.json"
fi

# Run sanity baselines (zero visual loading required)
for baseline in history_only const_vel_non_reactive oracle_gt; do
  python -m effect_jepa.eval.evaluate \
    --dataset "$TEST_DATASET" \
    --baseline "$baseline" \
    --protocol protocol_a \
    --out "$OUT_DIR/baseline_${baseline}_protocol_a.json"
done
