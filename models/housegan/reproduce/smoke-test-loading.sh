#!/usr/bin/env bash
# @file models/housegan/reproduce/smoke-test-loading.sh
# @brief Smoke-test the converted House-GAN checkpoint.
# @description
#   Loads the local checkpoint and generates one relation-conditioned sample.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Load the converted checkpoint and generate one sample.
# @noargs
# @option --help Display usage without starting uv or loading the checkpoint.
# @example
#   bash models/housegan/reproduce/smoke-test-loading.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf '%s\n' 'usage: bash models/housegan/reproduce/smoke-test-loading.sh'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf '%s\n' 'This script accepts no arguments; use --help for usage.' >&2
    return 2
  fi

  uv run --locked --package housegan \
    models/housegan/scripts/smoke_from_pretrained.py \
      --checkpoint-dir .cache/housegan/converted/housegan-floorplan-d
}

main "$@"
