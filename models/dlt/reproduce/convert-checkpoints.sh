#!/usr/bin/env bash
# @file models/dlt/reproduce/convert-checkpoints.sh
# @brief Convert the supplied DLT PubLayNet model directory.
# @description
#   Converts the existing local model directory into a DLT pipeline directory.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Convert the documented PubLayNet checkpoint directory.
# @noargs
# @option --help Display usage without running commands.
# @example
#   bash models/dlt/reproduce/convert-checkpoints.sh
main() {
  if [[ "${1:-}" == --help && $# -eq 1 ]]; then
    printf 'usage: bash models/dlt/reproduce/convert-checkpoints.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This command takes no arguments.\n' >&2
    return 2
  fi

  uv run --locked --package dlt \
    models/dlt/scripts/convert_original_checkpoint.py \
    --dataset publaynet \
    --checkpoint-dir .cache/dlt/original/checkpoint-799 \
    --output-dir .cache/dlt/converted/publaynet
}

main "$@"
