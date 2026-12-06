#!/usr/bin/env bash
# @file models/lace/reproduce/convert-checkpoints.sh
# @brief Convert both publicly available LACE checkpoints.
# @description
#   Replaces the two documented conversion outputs and writes their model cards.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Clear and recreate the two documented conversion directories.
# @noargs
# @option --help Display usage without removing or converting files.
# @example
#   bash models/lace/reproduce/convert-checkpoints.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/lace/reproduce/convert-checkpoints.sh [--help]\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'This step does not accept arguments.\n' >&2
    return 2
  fi

  rm -rf .cache/lace/converted/lace-publaynet .cache/lace/converted/lace-rico25
  uv run --package lace models/lace/scripts/convert_checkpoint.py \
    --dataset publaynet \
    --checkpoint .cache/lace/original/model/publaynet_best.pt \
    --output .cache/lace/converted/lace-publaynet
  uv run --package lace models/lace/scripts/convert_checkpoint.py \
    --dataset rico25 \
    --checkpoint .cache/lace/original/model/rico25_best.pt \
    --output .cache/lace/converted/lace-rico25
}

main "$@"
