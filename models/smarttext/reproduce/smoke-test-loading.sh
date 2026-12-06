#!/usr/bin/env bash
# @file models/smarttext/reproduce/smoke-test-loading.sh
# @brief Smoke-test the converted SmartText pipeline on CPU.
# @description
#   Loads the converted directory with from_pretrained and runs a small synthetic example.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Load the converted pipeline and run the scripted synthetic inference case.
# @noargs
# @option --help Display usage without loading a model.
# @example
#   bash models/smarttext/reproduce/smoke-test-loading.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/smarttext/reproduce/smoke-test-loading.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  uv run --package smarttext models/smarttext/scripts/smoke_from_pretrained.py \
    --checkpoint-dir .cache/smarttext/converted/smarttext-smt
}

main "$@"
