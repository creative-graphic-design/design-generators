#!/usr/bin/env bash
# @file models/birefnet/reproduce/convert-checkpoints.sh
# @brief Convert all pinned BiRefNet checkpoints.
# @description
#   Converts all 16 public checkpoints and saves one artifact directory per checkpoint.
#   Use the vendor extra for the pinned reference implementation.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Convert every pinned checkpoint.
# @noargs
# @option --help Display usage without downloading or converting checkpoints.
# @example
#   bash models/birefnet/reproduce/convert-checkpoints.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/birefnet/reproduce/convert-checkpoints.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This step takes no arguments.\n' >&2
    return 2
  fi

  local converted_root="${BIREFNET_CONVERTED_ROOT:-}"
  if [[ -z "$converted_root" ]]; then
    printf 'Set BIREFNET_CONVERTED_ROOT to the conversion output root.\n' >&2
    return 2
  fi

  uv run --locked --package birefnet --extra vendor \
    models/birefnet/scripts/convert_checkpoints.py \
    --checkpoint all --output-root "$converted_root"
}

main "$@"
