#!/usr/bin/env bash

# @file models/layoutganpp/reproduce/get-assets.sh
# @brief Download the original LayoutGAN++ checkpoints.
# @description Save the released checkpoints under .cache/layoutganpp/original.

set -Eeuo pipefail

uv run --package layoutganpp models/layoutganpp/scripts/download_original_weights.py \
  --output-dir .cache/layoutganpp/original \
  --dataset all
