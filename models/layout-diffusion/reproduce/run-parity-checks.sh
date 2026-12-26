#!/usr/bin/env bash
# @file models/layout-diffusion/reproduce/run-parity-checks.sh
# @brief Run LayoutDiffusion vendor parity checks.
# @description
#   Runs the existing package vendor parity tests with one selected CUDA device.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run the existing vendor parity tests for both datasets.
# @arg GPU_ID CUDA device index visible to this process.
# @option --help Display usage without running tests or loading models.
# @example
#   bash models/layout-diffusion/reproduce/run-parity-checks.sh "$GPU_ID"
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/layout-diffusion/reproduce/run-parity-checks.sh GPU_ID\n'
    return 0
  fi
  if [[ $# -ne 1 || -z "$1" || "$1" == *,* ]]; then
    printf 'Pass one CUDA device index as GPU_ID.\n' >&2
    return 2
  fi
  export CUDA_VISIBLE_DEVICES="$1"

  uv run --package layout-diffusion --with pytest pytest \
    models/layout-diffusion/tests -m vendor_parity
}

main "$@"
