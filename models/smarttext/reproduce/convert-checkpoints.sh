#!/usr/bin/env bash
# @file models/smarttext/reproduce/convert-checkpoints.sh
# @brief Convert the released SmartText and GDI BASNet checkpoints.
# @description
#   Writes the converted pipeline under the repository-local SmartText cache.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Convert both original checkpoints to the local SmartText pipeline.
# @noargs
# @option --help Display usage without loading or converting checkpoints.
# @example
#   bash models/smarttext/reproduce/convert-checkpoints.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/smarttext/reproduce/convert-checkpoints.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  uv run --package smarttext --extra convert models/smarttext/scripts/convert_original_checkpoint.py \
    --smt-checkpoint .cache/smarttext/original/SMT.pth \
    --basnet-checkpoint .cache/smarttext/original/gdi-basnet.pth \
    --output-dir .cache/smarttext/converted/smarttext-smt
}

main "$@"
