#!/usr/bin/env bash
# @file models/layout-diffusion/reproduce/run-parity-checks.sh
# @brief Run LayoutDiffusion vendor parity checks.
# @description
#   Runs the existing package vendor parity tests with one selected CUDA device.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run the existing vendor parity tests for both datasets.
# @noargs
# @option --help Display usage without running tests or loading models.
# @example
#   bash models/layout-diffusion/reproduce/run-parity-checks.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/layout-diffusion/reproduce/run-parity-checks.sh\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'This command takes no arguments.\n' >&2
    return 2
  fi
  if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
    printf 'Set CUDA_VISIBLE_DEVICES to one CUDA device index.\n' >&2
    return 2
  fi

  uv run --locked --package layout-diffusion pytest \
    models/layout-diffusion/tests -m vendor_parity
}

main "$@"
