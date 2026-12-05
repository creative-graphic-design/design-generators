#!/usr/bin/env bash
# @file models/cgb-dm/reproduce/get-assets.sh
# @brief Show CGB-DM asset placement instructions.
# @description
#   Runs the package helper, which reports where manually staged assets belong.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Print asset placement instructions without downloading data.
# @noargs
# @option --help Display usage without running uv.
# @example
#   bash models/cgb-dm/reproduce/get-assets.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/cgb-dm/reproduce/get-assets.sh\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  uv run --locked --package cgb-dm models/cgb-dm/scripts/download_original_assets.py
}

main "$@"
