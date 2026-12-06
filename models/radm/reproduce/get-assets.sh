#!/usr/bin/env bash
# @file models/radm/reproduce/get-assets.sh
# @brief Inspect the supplied RADM checkpoint.
# @description
#   Reads local checkpoint metadata without downloading or copying model assets.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Inspect the checkpoint staged at the documented cache path.
# @noargs
# @option --help Display usage without starting uv or reading a checkpoint.
# @example
#   bash models/radm/reproduce/get-assets.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf '%s\n' 'usage: bash models/radm/reproduce/get-assets.sh'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf '%s\n' 'This script accepts no arguments; use --help for usage.' >&2
    return 2
  fi

  uv run --package radm models/radm/scripts/inspect_original_checkpoint.py \
    --checkpoint .cache/radm/original/radm_cgl.pth
}

main "$@"
