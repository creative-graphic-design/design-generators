#!/usr/bin/env bash
# @file models/smarttext/reproduce/get-assets.sh
# @brief Download the released SmartText and GDI BASNet checkpoints.
# @description
#   Stores both original checkpoints and a retrieval manifest in the local cache.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Download the two released SmartText checkpoints and record their hashes.
# @noargs
# @option --help Display usage without downloading assets.
# @example
#   bash models/smarttext/reproduce/get-assets.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/smarttext/reproduce/get-assets.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  uv run --package smarttext --extra download models/smarttext/scripts/download_original_assets.py \
    --output-dir .cache/smarttext/original \
    --download

  printf '%s  %s\n' \
    '6449d9ba931ea5f6c4688c566ca9542626a5c9e453f732f3ef12345e61f3a85c' \
    '.cache/smarttext/original/SMT.pth' \
    '765035edb07d31207e12be8a692c04dbbff98703ebd33ee5dcc7b75219fe0140' \
    '.cache/smarttext/original/gdi-basnet.pth' \
    | sha256sum -c
}

main "$@"
