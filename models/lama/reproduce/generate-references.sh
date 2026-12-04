#!/usr/bin/env bash
# @file models/lama/reproduce/generate-references.sh
# @brief Generate reference tensors with the pinned LaMa implementation.
# @description
#   Runs the documented image and mask cases using CUDA_VISIBLE_DEVICES.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run original-code inference and save private reference fixtures.
# @option --help Display usage without initializing source or loading models.
# @example
#   CUDA_VISIBLE_DEVICES=0 bash models/lama/reproduce/generate-references.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'Set CUDA_VISIBLE_DEVICES to one device or empty for CPU, then run this script.\n'
    return 0
  fi
  if [[ $# -ne 0 || -z "${CUDA_VISIBLE_DEVICES+x}" || "${CUDA_VISIBLE_DEVICES-}" == *,* ]]; then
    printf 'Set CUDA_VISIBLE_DEVICES to one GPU index or UUID, or empty for CPU.\n' >&2
    return 2
  fi

  device=cuda
  if [[ -z "${CUDA_VISIBLE_DEVICES-}" ]]; then
    device=cpu
  fi

  uv run --locked --package lama --extra vendor models/lama/scripts/generate_reference_outputs.py \
    --device "$device" \
    --model-dir .cache/lama/source/big-lama \
    --input-dir .cache/lama/inputs/LaMa_test_images \
    --output .cache/lama/references/reference.pt \
    --source-revision 786f5936b27fb3dacd2b1ad799e4de968ea697e7
}

main "$@"
