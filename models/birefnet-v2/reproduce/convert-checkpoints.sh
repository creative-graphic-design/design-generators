#!/usr/bin/env bash
# @file models/birefnet-v2/reproduce/convert-checkpoints.sh
# @brief Validate and convert one released checkpoint selected by record name.
# @description
#   Acquires the selected source, verifies its hash, and validates model keys and shapes.
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Convert the selected released checkpoint.
# @arg $1 checkpoint record name
# @arg $2 output directory
# @example
#   bash models/birefnet-v2/reproduce/convert-checkpoints.sh dis5k_7b .cache/birefnet-v2/converted/dis5k_7b
main() {
  if [[ $# -ne 2 ]]; then
    printf 'Usage: %s CHECKPOINT_NAME OUTPUT_DIR\n' "$0" >&2
    return 2
  fi
  local extras=(--extra vendor)
  if [[ "$1" == "dis5k_7b" ]]; then
    extras+=(--extra drive)
  fi

  uv run --package birefnet-v2 "${extras[@]}" --locked models/birefnet-v2/scripts/convert_checkpoint.py "$1" "$2"
}

main "$@"
