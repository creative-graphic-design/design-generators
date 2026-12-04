#!/usr/bin/env bash
# @file models/lama/reproduce/smoke-test-loading.sh
# @brief Smoke-test the converted LaMa pipeline.
# @description
#   Loads the local converted artifact through the public pipeline without network access.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Load the converted model and processor in evaluation mode.
# @noargs
# @option --help Display usage without loading the local artifact.
# @example
#   bash models/lama/reproduce/smoke-test-loading.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/lama/reproduce/smoke-test-loading.sh\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'This script takes no arguments.\n' >&2
    return 2
  fi

  uv run --locked --package lama models/lama/scripts/smoke_test_hub_artifact.py \
    --model-path .cache/lama/converted/big-lama
}

main "$@"
