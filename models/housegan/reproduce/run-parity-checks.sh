#!/usr/bin/env bash
# @file models/housegan/reproduce/run-parity-checks.sh
# @brief Run required House-GAN vendor-parity tests.
# @description
#   Compares saved original-code references with the converted model on Colab.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Set GPU_ID to one available Colab GPU, then run the required parity comparison.
# @noargs
# @option --help Display usage without starting uv or loading models.
# @example
#   bash models/housegan/reproduce/run-parity-checks.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf '%s\n' 'usage: GPU_ID=0 bash models/housegan/reproduce/run-parity-checks.sh'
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
  export PARITY_REQUIRE=1
  uv run --locked --package housegan \
    pytest models/housegan/tests -m vendor_parity
}

main "$@"
