#!/usr/bin/env bash
# @file models/lace/reproduce/run-parity-checks.sh
# @brief Run LACE checkpoint conversion parity tests.
# @description
#   Checks local original checkpoints; unavailable RICO13 weights remain skipped.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run the documented vendor-parity test module.
# @arg $1 string One visible CUDA device index or UUID.
# @option --help Display usage without running pytest.
# @example
#   bash models/lace/reproduce/run-parity-checks.sh "$GPU_ID"
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/lace/reproduce/run-parity-checks.sh GPU_ID\n'
    return 0
  fi
  if [[ $# -ne 1 || -z "$1" || "$1" == *,* ]]; then
    printf 'Supply exactly one CUDA device index or UUID.\n' >&2
    return 2
  fi

  export CUDA_VISIBLE_DEVICES="$1"
  uv run --package lace --with pytest pytest \
    models/lace/tests/vendor_parity/test_lace_parity.py \
    -m vendor_parity -vv -rs
}

main "$@"
