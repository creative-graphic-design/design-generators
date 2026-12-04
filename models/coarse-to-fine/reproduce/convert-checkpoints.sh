#!/usr/bin/env bash
# @file models/coarse-to-fine/reproduce/convert-checkpoints.sh
# @brief Convert the original Coarse-to-Fine checkpoints.
# @description
#   Converts both datasets with the package's existing checkpoint runner.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Convert the RICO25 and PubLayNet source checkpoints.
# @noargs
# @option --help Display usage without loading or converting checkpoints.
# @example
#   bash models/coarse-to-fine/reproduce/convert-checkpoints.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/coarse-to-fine/reproduce/convert-checkpoints.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This command takes no arguments.\n' >&2
    return 2
  fi

  uv run --locked --package coarse-to-fine \
    models/coarse-to-fine/scripts/convert_checkpoint.py \
    --checkpoint .cache/coarse-to-fine/original/ckpts/rico/checkpoint.pth.tar \
    --dataset rico25 \
    --output-dir .cache/coarse-to-fine/converted/rico25

  uv run --locked --package coarse-to-fine \
    models/coarse-to-fine/scripts/convert_checkpoint.py \
    --checkpoint .cache/coarse-to-fine/original/ckpts/publaynet/checkpoint.pth.tar \
    --dataset publaynet \
    --output-dir .cache/coarse-to-fine/converted/publaynet
}

main "$@"
