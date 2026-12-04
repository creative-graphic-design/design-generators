#!/usr/bin/env bash
# @file models/coarse-to-fine/reproduce/smoke-test-loading.sh
# @brief Smoke-test both converted Coarse-to-Fine checkpoints.
# @description
#   Loads each local artifact and checks one generated layout.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Load and generate from both converted checkpoints.
# @noargs
# @option --help Display usage without loading checkpoints.
# @example
#   bash models/coarse-to-fine/reproduce/smoke-test-loading.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/coarse-to-fine/reproduce/smoke-test-loading.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This command takes no arguments.\n' >&2
    return 2
  fi

  uv run --locked --package coarse-to-fine \
    models/coarse-to-fine/scripts/smoke_from_pretrained.py \
    --path .cache/coarse-to-fine/converted/rico25 \
    --path .cache/coarse-to-fine/converted/publaynet
}

main "$@"
