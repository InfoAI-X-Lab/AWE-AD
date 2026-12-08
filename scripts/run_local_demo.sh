#!/usr/bin/env bash
set -euo pipefail

MMAD_ROOT="${MMAD_ROOT:-data/MMAD}"
MMAD_JSON="${MMAD_JSON:-data/MMAD/mmad.json}"
MODEL_PATH="${MODEL_PATH:-models/Qwen3.5-9B}"
OUT_DIR="${OUT_DIR:-outputs/server_qwen35_local_demo}"
PER_DATASET_TASK="${PER_DATASET_TASK:-1}"
SUPPORT_MODE="${SUPPORT_MODE:-random}"
DEVICE="${DEVICE:-auto}"
DTYPE="${DTYPE:-bf16}"

python scripts/run_mmad_qwen35.py \
  --backend local \
  --mmad-root "$MMAD_ROOT" \
  --mmad-json "$MMAD_JSON" \
  --domain-knowledge "$MMAD_ROOT/domain_knowledge.json" \
  --model-path "$MODEL_PATH" \
  --output-dir "$OUT_DIR" \
  --per-dataset-task "$PER_DATASET_TASK" \
  --datasets DS-MVTec VisA GoodsAD MVTec-LOCO \
  --num-shots 1 \
  --support-mode "$SUPPORT_MODE" \
  --grid-sizes 3 \
  --device "$DEVICE" \
  --dtype "$DTYPE" \
  --max-new-tokens 1200 \
  --temperature 0.0 \
  --support-max-side 768 \
  --max-full-side 1024 \
  --cleanup-packs
