#!/usr/bin/env bash
# @file models/radm/reproduce/run-parity-checks.sh
# @brief Run RADM source-level parity checks.
# @description
#   Set PARITY_REQUIRE=1 to require the local checkpoint-backed GPU parity path.
#   The vendor extra supplies Detectron2 for original-code architecture checks.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run source-level checks or require the supplied-checkpoint GPU checks.
# @arg $1 GPU_ID One CUDA device index or GPU UUID visible to this process.
# @option --help Display usage without starting uv or running parity tests.
# @example
#   bash models/radm/reproduce/run-parity-checks.sh "$GPU_ID"
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf '%s\n' 'usage: bash models/radm/reproduce/run-parity-checks.sh GPU_ID'
    printf '%s\n' 'Set PARITY_REQUIRE=1 to require checkpoint-backed GPU parity.'
    return 0
  fi

  if [[ $# -ne 1 || -z "$1" || "$1" == *,* ]]; then
    printf '%s\n' 'Pass exactly one CUDA device index or UUID.' >&2
    return 2
  fi

  export CUDA_VISIBLE_DEVICES="$1"
  if [[ "${PARITY_REQUIRE:-}" == 1 ]]; then
    PARITY_REQUIRE=1 \
      RADM_ORIGINAL_CHECKPOINT=.cache/radm/original/radm_cgl.pth \
      RADM_REFERENCE_DIR=.cache/radm/reference/cgl \
      RADM_VENDOR_ROOT=./vendor/radm \
      uv run --package radm --with pytest pytest models/radm/tests/vendor_parity -m vendor_parity
  else
    RADM_VENDOR_ROOT=./vendor/radm \
      uv run --package radm --with pytest pytest models/radm/tests/vendor_parity -m vendor_parity -rs
  fi
}

main "$@"
