#!/usr/bin/env bash
# @file models/ltnet/reproduce/convert-checkpoints.sh
# @brief Convert both original LT-Net checkpoints.
# @description
#   Writes local Transformers checkpoints for COCO and VG-MSDN.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

uv run --package ltnet models/ltnet/scripts/convert_original_checkpoint.py \
  --checkpoint-path .cache/ltnet/vendor/coco_F_seq2seq_v9_ablation_4/checkpoint_50_0.44139538748348955.pth \
  --cfg-path vendor/layout-transformer/configs/coco/coco_seq2seq_v9_ablation_4.yaml \
  --vocab-path .cache/ltnet/data/coco/object_pred_id2name.json \
  --dataset-name coco \
  --output-dir .cache/ltnet/converted/coco

uv run --package ltnet models/ltnet/scripts/convert_original_checkpoint.py \
  --checkpoint-path .cache/ltnet/vendor/vg_msdn_F_seq2seq_v24/checkpoint_50_0.16316922369277578.pth \
  --cfg-path vendor/layout-transformer/configs/vg_msdn/vg_msdn_seq2seq_v24.yaml \
  --vocab-path .cache/ltnet/data/vg_msdn/visual_genome/object_pred_id2name.json \
  --dataset-name vg_msdn \
  --output-dir .cache/ltnet/converted/vg_msdn
