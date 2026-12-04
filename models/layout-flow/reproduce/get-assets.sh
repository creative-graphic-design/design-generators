#!/usr/bin/env bash
# @file models/layout-flow/reproduce/get-assets.sh
# @brief Initialize the original source and download released LayoutFlow checkpoints.
# @description
#   Prepares the read-only source submodule and downloads both released checkpoints into the repository cache.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
cd -- "$repo_root"

# @description Initialize the original source and fetch both released checkpoints.
# @noargs
# @option --help Display usage without initializing the source or downloading checkpoints.
# @example
#   bash models/layout-flow/reproduce/get-assets.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/layout-flow/reproduce/get-assets.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  git submodule update --init vendor/layout-flow
  uv run --locked --package layout-flow models/layout-flow/scripts/download_original.py
}

main "$@"
