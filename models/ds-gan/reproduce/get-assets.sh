#!/usr/bin/env bash

# @file models/ds-gan/reproduce/get-assets.sh
# @brief Download the original DS-GAN weights and parity test assets.
# @description
#   Stores the downloaded checkpoint, backbones, canvases, and saliency maps in
#   the package cache.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Download the original assets used by the parity workflow.
# @noargs
# @option --help Display usage without downloading assets.
# @example
#   bash models/ds-gan/reproduce/get-assets.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf '%s\n' 'Usage: bash models/ds-gan/reproduce/get-assets.sh'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf '%s\n' 'This script accepts no arguments.' >&2
    return 2
  fi

  uv run --locked --package ds-gan --extra download \
    models/ds-gan/scripts/download_original.py \
    --output-dir .cache/ds-gan/original \
    --include-test-data
}

main "$@"
