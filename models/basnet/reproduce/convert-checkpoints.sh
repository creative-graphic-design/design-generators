#!/usr/bin/env bash
# @file models/basnet/reproduce/convert-checkpoints.sh
# @brief Convert the released BASNet checkpoint.
# @description
#   Converts the staged GDI checkpoint into a local Transformers model directory.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Convert the staged GDI checkpoint into the documented output directory.
# @noargs
# @option --help Display usage without loading or converting checkpoints.
# @example
#   bash models/basnet/reproduce/convert-checkpoints.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/basnet/reproduce/convert-checkpoints.sh\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'usage: bash models/basnet/reproduce/convert-checkpoints.sh\n' >&2
    return 2
  fi

  uv run --locked --package basnet \
    models/basnet/scripts/convert_original_checkpoint.py \
    --checkpoint .cache/basnet/original/gdi-basnet.pth \
    --output-dir .cache/basnet/converted/basnet-gdi
}

main "$@"
