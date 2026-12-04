#!/usr/bin/env bash
# @file models/lama/reproduce/convert-checkpoints.sh
# @brief Convert the released big-lama checkpoint.
# @description
#   Converts the extracted checkpoint into the package's local Transformers artifact.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Convert the extracted checkpoint directory.
# @noargs
# @option --help Display usage without loading a checkpoint.
# @example
#   bash models/lama/reproduce/convert-checkpoints.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/lama/reproduce/convert-checkpoints.sh\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'This script takes no arguments.\n' >&2
    return 2
  fi

  uv run --locked --package lama models/lama/scripts/convert_checkpoint.py \
    --checkpoint .cache/lama/source/big-lama/models/best.ckpt \
    --output-dir .cache/lama/converted/big-lama \
    --source-revision 05cb2be7f8dbe6ca7c6e78f4fc827a4b2baaa4a9
}

main "$@"
