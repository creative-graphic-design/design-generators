#!/usr/bin/env bash
# @file models/dlt/reproduce/smoke-test-loading.sh
# @brief Smoke-test loading the converted DLT PubLayNet pipeline.
# @description
#   Loads the converted model and prints its short sample output shapes.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Load the converted PubLayNet pipeline and sample it.
# @noargs
# @option --help Display usage without running commands.
# @example
#   bash models/dlt/reproduce/smoke-test-loading.sh
main() {
  if [[ "${1:-}" == --help && $# -eq 1 ]]; then
    printf 'usage: bash models/dlt/reproduce/smoke-test-loading.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This command takes no arguments.\n' >&2
    return 2
  fi

  uv run --locked --package dlt \
    models/dlt/scripts/smoke_from_pretrained.py \
    --path .cache/dlt/converted/publaynet
}

main "$@"
