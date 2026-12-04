#!/usr/bin/env bash
# @file models/housegan/reproduce/get-assets.sh
# @brief Record the staged House-GAN assets.
# @description
#   Writes a manifest for files already staged under the House-GAN cache path.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Record files staged under the repository cache path.
# @noargs
# @option --help Display usage without starting uv or inspecting assets.
# @example
#   bash models/housegan/reproduce/get-assets.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf '%s\n' 'usage: bash models/housegan/reproduce/get-assets.sh'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf '%s\n' 'This script accepts no arguments; use --help for usage.' >&2
    return 2
  fi

  uv run --locked --package housegan --extra download \
    models/housegan/scripts/download_original_assets.py \
      --assets-dir .cache/housegan/original \
      --output-dir .cache/housegan/original
}

main "$@"
