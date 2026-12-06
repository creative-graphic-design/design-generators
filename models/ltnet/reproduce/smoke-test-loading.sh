#!/usr/bin/env bash
# @file models/ltnet/reproduce/smoke-test-loading.sh
# @brief Smoke-test loading both converted LT-Net checkpoints.
# @description
#   Runs the package's local from_pretrained check for COCO and VG-MSDN.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

uv run --package ltnet models/ltnet/scripts/smoke_from_pretrained.py \
  --path .cache/ltnet/converted/coco \
  --path .cache/ltnet/converted/vg_msdn
