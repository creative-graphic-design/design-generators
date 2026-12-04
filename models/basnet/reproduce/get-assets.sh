#!/usr/bin/env bash
# @file models/basnet/reproduce/get-assets.sh
# @brief Download and verify the BASNet GDI checkpoint.
# @description
#   Downloads the SmartText assets, copies the GDI checkpoint, and verifies its digest.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Download and stage the checkpoint used by BASNet and SmartText.
# @noargs
# @option --help Display usage without downloading or inspecting assets.
# @example
#   bash models/basnet/reproduce/get-assets.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/basnet/reproduce/get-assets.sh\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'usage: bash models/basnet/reproduce/get-assets.sh\n' >&2
    return 2
  fi

  uv run --locked --package smarttext --extra download \
    models/smarttext/scripts/download_original_assets.py \
    --output-dir .cache/smarttext/original \
    --download

  mkdir -p .cache/basnet/original
  cp .cache/smarttext/original/gdi-basnet.pth \
    .cache/basnet/original/gdi-basnet.pth
  printf '%s  %s\n' \
    '765035edb07d31207e12be8a692c04dbbff98703ebd33ee5dcc7b75219fe0140' \
    '.cache/basnet/original/gdi-basnet.pth' \
    | sha256sum -c
}

main "$@"
