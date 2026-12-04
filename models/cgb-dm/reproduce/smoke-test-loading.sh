#!/usr/bin/env bash
# @file models/cgb-dm/reproduce/smoke-test-loading.sh
# @brief Smoke-test loading the converted CGB-DM pipeline.
# @description
#   Loads the PKU pipeline and runs one synthetic content-image call.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Load the converted PKU pipeline and print the output shape.
# @noargs
# @option --help Display usage without loading the pipeline.
# @example
#   bash models/cgb-dm/reproduce/smoke-test-loading.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/cgb-dm/reproduce/smoke-test-loading.sh\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  uv run --locked --package cgb-dm models/cgb-dm/scripts/smoke_from_pretrained.py \
    --path .cache/cgb-dm/converted/pku
}

main "$@"
