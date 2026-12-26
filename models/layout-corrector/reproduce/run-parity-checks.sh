#!/usr/bin/env bash
# @file models/layout-corrector/reproduce/run-parity-checks.sh
# @brief Run the Layout-Corrector vendor parity checks.
# @description
#   Runs the nine existing parity checks on one selected CUDA device.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
cd -- "$repo_root"

# @description Run the documented Layout-Corrector parity suite.
# @arg $1 string One visible CUDA device index or UUID.
# @option --help Show usage without loading models or downloading assets.
# @example
#   bash models/layout-corrector/reproduce/run-parity-checks.sh 0
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/layout-corrector/reproduce/run-parity-checks.sh GPU\n'
    return 0
  fi

  if [[ $# -ne 1 || -z "$1" || "$1" == -* || "$1" == *,* ]]; then
    printf 'Supply exactly one CUDA device.\n' >&2
    return 2
  fi

  export CUDA_VISIBLE_DEVICES="$1"
  uv run --package layout-corrector --extra vendor --with pytest pytest \
    models/layout-corrector/tests/vendor_parity \
    -q -m vendor_parity -s
}

main "$@"
