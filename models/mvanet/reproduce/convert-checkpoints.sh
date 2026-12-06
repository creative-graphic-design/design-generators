#!/usr/bin/env bash
# @file models/mvanet/reproduce/convert-checkpoints.sh
# @brief Convert the released MVANet inference checkpoint.
# @description
#   Converts the DIS5K checkpoint into package-local Transformers files.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Convert the released DIS5K inference checkpoint.
# @noargs
# @option --help Display usage without loading the checkpoint.
# @example
#   bash models/mvanet/reproduce/convert-checkpoints.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf '%s\n' 'usage: bash models/mvanet/reproduce/convert-checkpoints.sh'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf '%s\n' 'This script accepts no arguments; use --help for usage.' >&2
    return 2
  fi

  uv run --package mvanet \
    models/mvanet/scripts/convert_original_checkpoint.py \
    --checkpoint DIS5K \
    --source-checkpoint models/mvanet/.cache/Model_80.pth \
    --output-dir models/mvanet/.cache/converted
}

main "$@"
