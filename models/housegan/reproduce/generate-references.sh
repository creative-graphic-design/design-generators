#!/usr/bin/env bash
# @file models/housegan/reproduce/generate-references.sh
# @brief Generate fixed House-GAN references.
# @description
#   Runs target D rows 0, 6, and 42 with seed 0 on one selected CUDA GPU.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Generate the fixed reference set on one selected CUDA device.
# @arg $1 GPU_ID CUDA device index for this run.
# @option --help Display usage without starting uv or loading models.
# @example
#   bash models/housegan/reproduce/generate-references.sh "$GPU_ID"
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf '%s\n' 'usage: bash models/housegan/reproduce/generate-references.sh "$GPU_ID"'
    return 0
  fi

  if [[ $# -ne 1 || -z "$1" || "$1" == *,* ]]; then
    printf '%s\n' 'Pass one CUDA device index.' >&2
    return 2
  fi

  local gpu_id="$1"
  export CUDA_VISIBLE_DEVICES="$gpu_id"
  uv run --package housegan \
    models/housegan/scripts/generate_reference_outputs.py \
      --vendor-dir ./vendor/housegan \
      --assets-dir .cache/housegan/original \
      --checkpoint .cache/housegan/original/exp_demo_D_500000.pth \
      --target-set D \
      --indices 0 6 42 \
      --seed 0 \
      --output-dir .cache/housegan/parity/housegan-floorplan-d
}

main "$@"
