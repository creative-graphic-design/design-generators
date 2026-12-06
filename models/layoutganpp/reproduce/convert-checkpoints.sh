#!/usr/bin/env bash

# @file models/layoutganpp/reproduce/convert-checkpoints.sh
# @brief Convert all original LayoutGAN++ checkpoints.
# @description Convert each dataset checkpoint into a local model directory.

set -Eeuo pipefail

uv run --package layoutganpp models/layoutganpp/scripts/convert_original_checkpoint.py \
  --input-checkpoint .cache/layoutganpp/original/layoutganpp_rico.pth.tar \
  --output-dir .cache/layoutganpp/converted/layoutganpp-rico

uv run --package layoutganpp models/layoutganpp/scripts/convert_original_checkpoint.py \
  --input-checkpoint .cache/layoutganpp/original/layoutganpp_publaynet.pth.tar \
  --output-dir .cache/layoutganpp/converted/layoutganpp-publaynet

uv run --package layoutganpp models/layoutganpp/scripts/convert_original_checkpoint.py \
  --input-checkpoint .cache/layoutganpp/original/layoutganpp_magazine.pth.tar \
  --output-dir .cache/layoutganpp/converted/layoutganpp-magazine
