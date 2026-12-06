#!/usr/bin/env bash

# @file models/layoutganpp/reproduce/generate-references.sh
# @brief Generate vendor-reference fixtures for all released datasets.
# @description Run the original generator for Rico, PubLayNet, and Magazine.
# @arg $GPU_ID string GPU index exposed as CUDA device 0 to the wrapped commands.
# @example bash models/layoutganpp/reproduce/generate-references.sh "$GPU_ID"

set -Eeuo pipefail

if [[ "${1-}" == "--help" && $# -eq 1 ]]; then printf 'Usage: bash %s "$GPU_ID"\n' "${BASH_SOURCE[0]}"; exit 0; fi
if [[ $# -ne 1 || -z "$1" || "$1" == *,* ]]; then printf 'Usage: bash %s "$GPU_ID"\n' "${BASH_SOURCE[0]}" >&2; exit 2; fi
GPU_ID="$1"
export CUDA_VISIBLE_DEVICES="$GPU_ID"

uv run --package layoutganpp models/layoutganpp/scripts/generate_reference.py \
  --vendor-dir vendor/const-layout \
  --checkpoint .cache/layoutganpp/original/layoutganpp_rico.pth.tar \
  --output .cache/layoutganpp/fixtures/rico/reference_seed0.pt \
  --seed 0 \
  --batch-size 3

uv run --package layoutganpp models/layoutganpp/scripts/generate_reference.py \
  --vendor-dir vendor/const-layout \
  --checkpoint .cache/layoutganpp/original/layoutganpp_publaynet.pth.tar \
  --output .cache/layoutganpp/fixtures/publaynet/reference_seed0.pt \
  --seed 0 \
  --batch-size 3

uv run --package layoutganpp models/layoutganpp/scripts/generate_reference.py \
  --vendor-dir vendor/const-layout \
  --checkpoint .cache/layoutganpp/original/layoutganpp_magazine.pth.tar \
  --output .cache/layoutganpp/fixtures/magazine/reference_seed0.pt \
  --seed 0 \
  --batch-size 3
