#!/usr/bin/env bash
# @file models/ralf/reproduce/generate-references.sh
# @brief Generate the original RALF reference output.
# @description
#   Runs the selected vendor inference job on one visible CUDA device.

set -Eeuo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd -- "$repo_root"

# @description Generate the documented original-code reference output.
# @arg $1 GPU_ID CUDA device index for vendor reference inference.
# @option --help Show usage without loading models or generating outputs.
# @example
#   bash models/ralf/reproduce/generate-references.sh "$GPU_ID"
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'Usage: bash models/ralf/reproduce/generate-references.sh GPU_ID (one numeric CUDA device index)\n'
    return 0
  fi
  if [[ $# -ne 1 || -z "$1" || "$1" == *,* || ! "$1" =~ ^[0-9]+$ ]]; then
    printf 'Supply exactly one CUDA device index.\n' >&2
    return 2
  fi

  local gpu_id="$1"
  export CUDA_VISIBLE_DEVICES="$gpu_id"
  uv run --package ralf --extra vendor models/ralf/scripts/generate_reference_outputs.py \
    --job-dir .cache/ralf/cache/training_logs/ralf_uncond_cgl \
    --cache-dir .cache/ralf/cache \
    --output-dir .cache/ralf/references \
    --seed 0 \
    --split test \
    --gpu "$gpu_id" \
    --condition-type uncond \
    --batch-size 1 \
    --run-vendor
}

main "$@"
