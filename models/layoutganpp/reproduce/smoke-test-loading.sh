#!/usr/bin/env bash

# @file models/layoutganpp/reproduce/smoke-test-loading.sh
# @brief Smoke-test loading each converted LayoutGAN++ checkpoint.
# @description Load every converted directory and run one conditioned sample.

set -Eeuo pipefail

uv run --package layoutganpp models/layoutganpp/scripts/smoke_from_pretrained.py \
  --path .cache/layoutganpp/converted/layoutganpp-rico \
  --path .cache/layoutganpp/converted/layoutganpp-publaynet \
  --path .cache/layoutganpp/converted/layoutganpp-magazine
