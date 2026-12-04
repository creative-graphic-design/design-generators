#!/usr/bin/env bash

# @file models/ds-gan/reproduce/smoke-test-loading.sh
# @brief Smoke-test local DS-GAN pipeline loading and inference.
# @description
#   Loads the converted pipeline from the package cache and runs one input.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Load the converted checkpoint and run the local smoke check.
# @noargs
# @option --help Display usage without loading the pipeline.
# @example
#   bash models/ds-gan/reproduce/smoke-test-loading.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf '%s\n' 'Usage: bash models/ds-gan/reproduce/smoke-test-loading.sh'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf '%s\n' 'This script accepts no arguments.' >&2
    return 2
  fi

  uv run --locked --package ds-gan \
    models/ds-gan/scripts/smoke_from_pretrained.py \
    --path .cache/ds-gan/converted/ds-gan-pku-posterlayout
}

main "$@"
