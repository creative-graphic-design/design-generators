#!/usr/bin/env bash
# @file models/layout-dm/reproduce/get-assets.sh
# @brief Obtain the original LayoutDM assets.
# @description
#   Initialize the original-code submodule and download the starter checkpoint
#   bundle into the repository cache. Asset acquisition needs network access.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Initialize the original source and download its starter assets.
# @noargs
# @option --help Display usage without initializing sources or downloading assets.
# @example
#   bash models/layout-dm/reproduce/get-assets.sh
main() {
  if [[ "$#" -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/layout-dm/reproduce/get-assets.sh\n'
    return 0
  fi
  if [[ "$#" -ne 0 ]]; then
    printf 'This command takes no arguments. Use --help for usage.\n' >&2
    return 2
  fi

  git submodule update --init vendor/layout-dm
  uv run --locked --package layout-dm models/layout-dm/scripts/download_original.py \
    --output-dir .cache/layout-dm/original
}

main "$@"
