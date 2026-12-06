#!/usr/bin/env bash
# @file models/layout-corrector/reproduce/get-assets.sh
# @brief Download the Layout-Corrector and nested LayoutDM starter kits.
# @description
#   Runs both existing download commands and stores their outputs in the documented cache paths.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
cd -- "$repo_root"

# @description Download both starter kits into the existing cache locations.
# @noargs
# @option --help Show usage without downloading assets.
# @example
#   bash models/layout-corrector/reproduce/get-assets.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/layout-corrector/reproduce/get-assets.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  uv run --package layout-corrector --extra download models/layout-corrector/scripts/download_original.py \
    --output-dir .cache/layout-corrector/original
  uv run --package layout-dm --extra download models/layout-dm/scripts/download_original.py \
    --output-dir .cache/layout-dm/original
}

main "$@"
