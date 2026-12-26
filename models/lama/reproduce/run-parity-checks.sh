#!/usr/bin/env bash
# @file models/lama/reproduce/run-parity-checks.sh
# @brief Run LaMa tensor parity and package tests.
# @description
#   Requires reference and converted artifacts and uses CUDA_VISIBLE_DEVICES.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Compare reference tensors and run conversion and pipeline tests.
# @option --help Display usage without running tests.
# @example
#   CUDA_VISIBLE_DEVICES=0 bash models/lama/reproduce/run-parity-checks.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'Set CUDA_VISIBLE_DEVICES to one device or empty for CPU, then run this script.\n'
    return 0
  fi
  if [[ $# -ne 0 || -z "${CUDA_VISIBLE_DEVICES+x}" || "${CUDA_VISIBLE_DEVICES-}" == *,* ]]; then
    printf 'Set CUDA_VISIBLE_DEVICES to one GPU index or UUID, or empty for CPU.\n' >&2
    return 2
  fi

  PARITY_REQUIRE=1 uv run --package lama --with pytest --with pytest-cov pytest \
    models/lama/tests/vendor_parity -m vendor_parity
  uv run --package lama --with pytest --with pytest-cov pytest \
    models/lama/tests/test_conversion_lama.py \
    models/lama/tests/test_pipeline_lama.py
}

main "$@"
