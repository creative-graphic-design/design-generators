#!/usr/bin/env bash
# @file models/housegan/reproduce/generate-references.sh
# @brief Generate fixed House-GAN references.
# @description
#   Runs target D rows 0, 6, and 42 with seed 0 on the selected Colab GPU.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Set GPU_ID to one available Colab GPU, then generate the fixed reference set.
# @noargs
# @option --help Display usage without starting uv or loading models.
# @example
#   bash models/housegan/reproduce/generate-references.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf '%s\n' 'usage: GPU_ID=0 bash models/housegan/reproduce/generate-references.sh'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf '%s\n' 'This script accepts no arguments; use --help for usage.' >&2
    return 2
  fi

  if [[ -z "${GPU_ID:-}" || "$GPU_ID" == *,* ]]; then
    printf '%s\n' 'Set GPU_ID to one available CUDA device before running.' >&2
    return 2
  fi

  export CUDA_VISIBLE_DEVICES="$GPU_ID"
  uv run --locked --package housegan \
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
