#!/usr/bin/env bash
# @file models/housegan/reproduce/run-parity-checks.sh
# @brief Run required House-GAN vendor-parity tests.
# @description
#   Compares saved original-code references with the converted model on one CUDA GPU.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run the required parity comparison on one selected CUDA device.
# @arg $1 GPU_ID CUDA device index for this run.
# @option --help Display usage without starting uv or loading models.
# @example
#   bash models/housegan/reproduce/run-parity-checks.sh "$GPU_ID"
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf '%s\n' 'usage: bash models/housegan/reproduce/run-parity-checks.sh "$GPU_ID"'
    return 0
  fi

  if [[ $# -ne 1 || -z "$1" || "$1" == *,* ]]; then
    printf '%s\n' 'Pass one CUDA device index.' >&2
    return 2
  fi

  local gpu_id="$1"
  export CUDA_VISIBLE_DEVICES="$gpu_id"
  export PARITY_REQUIRE=1
  uv run --package housegan --with pytest \
    pytest models/housegan/tests -m vendor_parity
}

main "$@"
