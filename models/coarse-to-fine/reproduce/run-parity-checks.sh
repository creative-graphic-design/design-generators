#!/usr/bin/env bash
# @file models/coarse-to-fine/reproduce/run-parity-checks.sh
# @brief Compare both converted datasets with vendor references.
# @description
#   Runs the existing vendor-parity tests with the selected CUDA device.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Compare package outputs with both cached vendor references.
# @arg $1 GPU_ID CUDA device index or UUID for this run.
# @option --help Display usage without running parity tests.
# @example
#   GPU_ID="${GPU_ID:?Set GPU_ID to one CUDA device index or UUID}"
#   bash models/coarse-to-fine/reproduce/run-parity-checks.sh "$GPU_ID"
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/coarse-to-fine/reproduce/run-parity-checks.sh "$GPU_ID"\n'
    return 0
  fi

  if [[ $# -ne 1 || -z "$1" || "$1" == *,* ]]; then
    printf 'Pass one GPU_ID device index or UUID.\n' >&2
    return 2
  fi

  local GPU_ID="$1"
  export CUDA_VISIBLE_DEVICES="$GPU_ID"

  uv run --package coarse-to-fine --with pytest pytest \
    models/coarse-to-fine/tests/vendor_parity \
    -m vendor_parity \
    -q
}

main "$@"
