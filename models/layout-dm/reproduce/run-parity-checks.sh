#!/usr/bin/env bash
# @file models/layout-dm/reproduce/run-parity-checks.sh
# @brief Run LayoutDM vendor parity tests.
# @description
#   Compare both dataset fixture sets with the package on one selected CUDA
#   device. This step requires Colab with a GPU runtime and generated fixtures.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run the package's documented vendor parity test selection.
# @arg $1 string One selected CUDA device index or UUID.
# @option --help Display usage without running tests.
# @example
#   bash models/layout-dm/reproduce/run-parity-checks.sh 0
main() {
  if [[ "$#" -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/layout-dm/reproduce/run-parity-checks.sh GPU\n'
    return 0
  fi
  if [[ "$#" -ne 1 || -z "$1" || "$1" == *,* ]]; then
    printf 'Supply exactly one CUDA device index or UUID. Use --help for usage.\n' >&2
    return 2
  fi

  export CUDA_VISIBLE_DEVICES="$1"
  if ! uv run --locked --package layout-dm python -c \
    'import sys, torch; sys.exit(0 if torch.cuda.is_available() and torch.cuda.device_count() == 1 else 1)'; then
    printf 'The selected CUDA device is unavailable. Check GPU visibility before retrying.\n' >&2
    return 2
  fi

  uv run --locked --package layout-dm pytest models/layout-dm/tests/vendor_parity -m vendor_parity -rs
}

main "$@"
