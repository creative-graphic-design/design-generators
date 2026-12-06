#!/usr/bin/env bash
# @file models/mvanet/reproduce/smoke-test-loading.sh
# @brief Load the converted MVANet checkpoint and image processor.
# @description
#   Checks local serialization loading without running inference.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Load the converted model and processor without inference.
# @noargs
# @option --help Display usage without loading the checkpoint.
# @example
#   bash models/mvanet/reproduce/smoke-test-loading.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf '%s\n' 'usage: bash models/mvanet/reproduce/smoke-test-loading.sh'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf '%s\n' 'This script accepts no arguments; use --help for usage.' >&2
    return 2
  fi

  uv run --package mvanet \
    models/mvanet/scripts/smoke_from_pretrained.py \
    --model-path models/mvanet/.cache/converted
}

main "$@"
