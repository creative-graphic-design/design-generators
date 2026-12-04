#!/usr/bin/env bash
# @file models/coarse-to-fine/reproduce/get-assets.sh
# @brief Download the original Coarse-to-Fine checkpoints.
# @description
#   Saves the RICO25 and PubLayNet checkpoints under the package cache.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Download both original checkpoints into the package cache.
# @noargs
# @option --help Display usage without downloading assets.
# @example
#   bash models/coarse-to-fine/reproduce/get-assets.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/coarse-to-fine/reproduce/get-assets.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This command takes no arguments.\n' >&2
    return 2
  fi

  uv run --locked --package coarse-to-fine \
    models/coarse-to-fine/scripts/download_original.py \
    --output-dir .cache/coarse-to-fine/original
}

main "$@"
