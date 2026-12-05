#!/usr/bin/env bash

# @file models/canvas-vae/reproduce/smoke-test-loading.sh
# @brief Smoke-test the converted RICO checkpoint.
# @description
#   Loads the converted checkpoint through the package's from_pretrained path.

set -Eeuo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."

# @description Load and check the fixed converted RICO checkpoint.
# @noargs
# @option --help Show usage without loading a checkpoint.
# @example
#   bash models/canvas-vae/reproduce/smoke-test-loading.sh
main() {
  if [[ "${1:-}" == --help && $# -eq 1 ]]; then
    printf 'usage: bash models/canvas-vae/reproduce/smoke-test-loading.sh\n'
    return 0
  fi
  if (($# != 0)); then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  uv run --locked --package canvas-vae models/canvas-vae/scripts/smoke_from_pretrained.py --checkpoint .cache/canvas-vae/converted/initial
}

main "$@"
