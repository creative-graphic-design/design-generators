#!/usr/bin/env bash
# @file models/radm/reproduce/generate-references.sh
# @brief Record RADM reference-run inputs and outputs.
# @description
#   Requires the local RADM source, checkpoint, CGL data, text features and one GPU.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Prepare metadata for the selected original-code reference run.
# @arg $1 GPU_ID One CUDA device index or GPU UUID visible to this process.
# @option --help Display usage without starting uv or checking assets.
# @example
#   bash models/radm/reproduce/generate-references.sh "$GPU_ID"
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf '%s\n' 'usage: bash models/radm/reproduce/generate-references.sh GPU_ID'
    return 0
  fi

  if [[ $# -ne 1 || -z "$1" || "$1" == *,* ]]; then
    printf '%s\n' 'Pass exactly one CUDA device index or UUID.' >&2
    return 2
  fi

  export CUDA_VISIBLE_DEVICES="$1"
  uv run --package radm models/radm/scripts/generate_reference_outputs.py \
    --vendor-root ./vendor/radm \
    --checkpoint .cache/radm/original/radm_cgl.pth \
    --dataset-root .cache/radm/data/cgl \
    --text-feature-root .cache/radm/text_features/cgl \
    --output-dir .cache/radm/reference/cgl \
    --seed 1 \
    --device cuda:0
}

main "$@"
