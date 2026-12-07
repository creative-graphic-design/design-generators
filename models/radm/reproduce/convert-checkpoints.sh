#!/usr/bin/env bash
# @file models/radm/reproduce/convert-checkpoints.sh
# @brief Convert the supplied RADM checkpoint.
# @description
#   Saves one local CGL pipeline without downloading or redistributing weights.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Convert the supplied checkpoint into the local pipeline format.
# @noargs
# @option --help Display usage without starting uv or reading a checkpoint.
# @example
#   bash models/radm/reproduce/convert-checkpoints.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf '%s\n' 'usage: bash models/radm/reproduce/convert-checkpoints.sh'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf '%s\n' 'This script accepts no arguments; use --help for usage.' >&2
    return 2
  fi

  uv run --package radm models/radm/scripts/convert_original_checkpoint.py \
    --checkpoint .cache/radm/original/radm_cgl.pth \
    --dataset-name cgl \
    --output-dir .cache/radm/converted/cgl
}

main "$@"
