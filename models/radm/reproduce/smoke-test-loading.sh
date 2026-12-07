#!/usr/bin/env bash
# @file models/radm/reproduce/smoke-test-loading.sh
# @brief Load and sample the converted RADM pipeline.
# @description
#   Runs the existing tiny CPU-capable smoke sample against the local CGL pipeline.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Load and sample the converted pipeline at its documented cache path.
# @noargs
# @option --help Display usage without starting uv or loading a model.
# @example
#   bash models/radm/reproduce/smoke-test-loading.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf '%s\n' 'usage: bash models/radm/reproduce/smoke-test-loading.sh'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf '%s\n' 'This script accepts no arguments; use --help for usage.' >&2
    return 2
  fi

  uv run --package radm models/radm/scripts/smoke_from_pretrained.py \
    --path .cache/radm/converted/cgl
}

main "$@"
