#!/usr/bin/env bash
# @file models/posterllama/reproduce/get-assets.sh
# @brief Inspect or optionally download PosterLlama checkpoint assets.
# @description
#   Lists the original repository files and can fetch its raw checkpoint.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Inspect original asset metadata and optionally download the raw checkpoint.
# @noargs
# @option --download Fetch pytorch_model.bin into the package cache.
# @option --help Display usage without starting uv or accessing the Hub.
# @example
#   bash models/posterllama/reproduce/get-assets.sh
#   bash models/posterllama/reproduce/get-assets.sh --download
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf '%s\n' 'usage: bash models/posterllama/reproduce/get-assets.sh [--download]'
    return 0
  fi

  if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --download ) ]]; then
    printf '%s\n' 'Use no arguments or --download; use --help for usage.' >&2
    return 2
  fi

  local download_args=()
  if [[ $# -eq 1 ]]; then
    download_args=(--download --cache-dir ./.cache/posterllama/original)
  fi

  uv run --package posterllama \
    models/posterllama/scripts/download_original_assets.py \
      "${download_args[@]}"
}

main "$@"
