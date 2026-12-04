#!/usr/bin/env bash
# @file models/coarse-to-fine/reproduce/run-parity-checks.sh
# @brief Compare both converted datasets with vendor references.
# @description
#   Runs the existing vendor-parity tests with the selected CUDA device.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Compare package outputs with both cached vendor references.
# @noargs
# @option --help Display usage without running parity tests.
# @example
#   bash models/coarse-to-fine/reproduce/run-parity-checks.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/coarse-to-fine/reproduce/run-parity-checks.sh GPU_ID\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This command takes no arguments.\n' >&2
    return 2
  fi

  if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
    printf 'Set CUDA_VISIBLE_DEVICES to one device index or UUID.\n' >&2
    return 2
  fi

  uv run --locked --package coarse-to-fine pytest \
    models/coarse-to-fine/tests/vendor_parity \
    -m vendor_parity \
    -q
}

main "$@"
