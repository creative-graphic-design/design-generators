#!/usr/bin/env bash
# @file models/ltnet/reproduce/generate-references.sh
# @brief Generate references from both original LT-Net checkpoints.
# @description
#   Exports the fixed COCO and VG-MSDN samples used by the parity tests.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

uv run --package ltnet --extra vendor \
  --with coloredlogs --with bounding-box --with opencv-python-headless \
  --with matplotlib --with scikit-image --with scikit-learn --with pycocotools \
  --with joblib --with tqdm --with tensorboard \
  models/ltnet/scripts/export_reference.py \
  --vendor-root vendor/layout-transformer \
  --cfg-path vendor/layout-transformer/configs/coco/coco_seq2seq_v9_ablation_4.yaml \
  --checkpoint-path .cache/ltnet/vendor/coco_F_seq2seq_v9_ablation_4/checkpoint_50_0.44139538748348955.pth \
  --data-dir .cache/ltnet/data/coco \
  --dataset-name coco \
  --sample-indices 0 \
  --output-dir .cache/ltnet/reference/coco \
  --seed 0

uv run --package ltnet --extra vendor \
  --with coloredlogs --with bounding-box --with opencv-python-headless \
  --with matplotlib --with scikit-image --with scikit-learn --with pycocotools \
  --with joblib --with tqdm --with tensorboard \
  models/ltnet/scripts/export_reference.py \
  --vendor-root vendor/layout-transformer \
  --cfg-path vendor/layout-transformer/configs/vg_msdn/vg_msdn_seq2seq_v24.yaml \
  --checkpoint-path .cache/ltnet/vendor/vg_msdn_F_seq2seq_v24/checkpoint_50_0.16316922369277578.pth \
  --data-dir .cache/ltnet/data/vg_msdn/visual_genome \
  --dataset-name vg_msdn \
  --sample-indices 0 \
  --output-dir .cache/ltnet/reference/vg_msdn \
  --seed 0
