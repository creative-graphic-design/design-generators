#!/usr/bin/env bash
# @file models/dlt/reproduce/run-parity-checks.sh
# @brief Run the gated DLT parity test suite.
# @description
#   Requires reference metadata and the vendor dependencies for the test suite.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run DLT vendor parity tests with required evidence enabled.
# @noargs
# @option --help Display usage without running commands.
# @example
#   CUDA_VISIBLE_DEVICES=0 bash models/dlt/reproduce/run-parity-checks.sh
main() {
  if [[ "${1:-}" == --help && $# -eq 1 ]]; then
    printf 'usage: bash models/dlt/reproduce/run-parity-checks.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This command takes no arguments.\n' >&2
    return 2
  fi

  if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
    printf 'Set CUDA_VISIBLE_DEVICES to exactly one device.\n' >&2
    return 2
  fi

  PARITY_REQUIRE=1 uv run --package dlt --extra vendor --with pytest \
    pytest models/dlt/tests/vendor_parity -m vendor_parity
}

main "$@"
