#!/usr/bin/env bash
# @file models/birefnet-v2/reproduce/convert-checkpoints.sh
# @brief Validate and convert one released checkpoint selected by record name.
# @description
#   Verifies the recorded checkpoint hash and all state-dictionary keys and shapes.
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Convert the selected released checkpoint.
# @arg $1 checkpoint record name
# @arg $2 output directory
# @example
#   bash models/birefnet-v2/reproduce/convert-checkpoints.sh dis5k_l .cache/birefnet-v2/converted/dis5k_l
main() {
  if [[ $# -ne 2 ]]; then
    printf 'Usage: %s CHECKPOINT_NAME OUTPUT_DIR\n' "$0" >&2
    return 2
  fi
  uv run --package birefnet-v2 --extra vendor --locked models/birefnet-v2/scripts/convert_checkpoint.py "$1" "$2"
}

main "$@"
