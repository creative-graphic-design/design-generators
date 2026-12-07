#!/usr/bin/env bash
# @file models/lace/reproduce/get-assets.sh
# @brief Prepare the LACE source and original checkpoint archive.
# @description
#   Initializes the vendor submodule and downloads the published model archive.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Initialize the source submodule and download the release archive.
# @noargs
# @option --help Display usage without initializing source or downloading files.
# @example
#   bash models/lace/reproduce/get-assets.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/lace/reproduce/get-assets.sh [--help]\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'This step does not accept arguments.\n' >&2
    return 2
  fi

  git submodule update --init vendor/lace
  uv run --package lace models/lace/scripts/download_vendor_assets.py \
    --output-dir .cache/lace/original \
    --filename model.tar.gz \
    --extract
}

main "$@"
