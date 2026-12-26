#!/usr/bin/env bash
# @file models/ltnet/reproduce/get-assets.sh
# @brief Download the original LT-Net assets.
# @description
#   Initializes the original source and downloads checkpoints and dataset metadata.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

git submodule update --init vendor/layout-transformer
uv run --package ltnet --extra download \
  models/ltnet/scripts/download_weights.py \
  --output-dir .cache/ltnet/vendor

mkdir -p .cache/ltnet/data/coco
curl -L -o .cache/ltnet/data/coco/annotations_trainval2017.zip \
  http://images.cocodataset.org/annotations/annotations_trainval2017.zip
curl -L -o .cache/ltnet/data/coco/stuff_trainval2017.zip \
  http://calvin.inf.ed.ac.uk/wp-content/uploads/data/cocostuffdataset/stuff_trainval2017.zip

(
  cd .cache/ltnet/data/coco
  unzip -o annotations_trainval2017.zip \
    annotations/instances_train2017.json annotations/instances_val2017.json
  unzip -o stuff_trainval2017.zip stuff_train2017.json stuff_val2017.json
  mv annotations/instances_train2017.json annotations/instances_val2017.json .
  rmdir annotations
)

mkdir -p .cache/ltnet/data/vg_msdn/visual_genome
uv run --with gdown gdown \
  https://drive.google.com/uc?id=1WjetLwwH3CptxACrXnc1NCcccWUVDO76 \
  -O .cache/ltnet/data/vg_msdn/vg_msdn.zip
unzip -o .cache/ltnet/data/vg_msdn/vg_msdn.zip \
  -d .cache/ltnet/data/vg_msdn/visual_genome
