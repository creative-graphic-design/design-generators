#!/usr/bin/env bash
# @file models/layout-flow/reproduce/run-parity-checks.sh
# @brief Run LayoutFlow checkpoint and training-hook parity suites.
# @description
#   Uses the caller's CUDA_VISIBLE_DEVICES selection to run both suites without starting full training.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
cd -- "$repo_root"

# @description Run both existing LayoutFlow vendor parity suites on CUDA_VISIBLE_DEVICES.
# @noargs
# @option --help Display usage without running pytest.
# @example
#   bash models/layout-flow/reproduce/run-parity-checks.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/layout-flow/reproduce/run-parity-checks.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
    printf 'Set CUDA_VISIBLE_DEVICES to exactly one CUDA device index or UUID.\n' >&2
    return 2
  fi

  uv run --package layout-flow --extra vendor --with pytest pytest \
    models/layout-flow/tests/vendor_parity -m vendor_parity -rs
  PARITY_REQUIRE=1 uv run --package layout-flow --extra training --extra vendor --with pytest pytest \
    models/layout-flow/tests/vendor_parity/test_layout_flow_training_parity.py \
    -m "vendor_parity and training" -rs
}

main "$@"
