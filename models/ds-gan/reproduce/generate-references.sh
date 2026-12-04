#!/usr/bin/env bash

# @file models/ds-gan/reproduce/generate-references.sh
# @brief Generate the original PosterLayout reference fixture.
# @description
#   Uses the selected CUDA device and writes the fixed-seed PKU test fixture.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run the fixed-seed original-code reference generation.
# @noargs
# @option --help Display usage without loading models or assets.
# @example
#   bash models/ds-gan/reproduce/generate-references.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf '%s\n' 'Usage: bash models/ds-gan/reproduce/generate-references.sh'
    printf '%s\n' 'Requires a CUDA-enabled host and CUDA_VISIBLE_DEVICES set to one device.'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf '%s\n' 'This script accepts no arguments.' >&2
    return 2
  fi

  if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
    printf '%s\n' 'Set CUDA_VISIBLE_DEVICES to one selected device index or UUID.' >&2
    return 2
  fi

  uv run --locked --package ds-gan --extra vendor \
    models/ds-gan/scripts/generate_reference_outputs.py \
    --vendor-dir vendor/posterlayout-cvpr2023 \
    --checkpoint .cache/ds-gan/original/DS-GAN-Epoch300.pth \
    --dataset-root .cache/ds-gan/original/Dataset/test \
    --output .cache/ds-gan/fixtures/pku/reference_seed0.pt \
    --seed 0 \
    --batch-size 4
}

main "$@"
