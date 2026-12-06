#!/usr/bin/env bash
# @file models/layout-corrector/reproduce/smoke-test-loading.sh
# @brief Smoke-test loading the converted Layout-Corrector checkpoint.
# @description
#   Loads the RICO25 smoke pipeline produced by the checkpoint conversion step.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
cd -- "$repo_root"

# @description Load the converted pipeline and run its deterministic smoke inference.
# @noargs
# @option --help Show usage without loading a model.
# @example
#   bash models/layout-corrector/reproduce/smoke-test-loading.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/layout-corrector/reproduce/smoke-test-loading.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  uv run --package layout-corrector models/layout-corrector/scripts/smoke_from_pretrained.py \
    --path .cache/layout-corrector/converted/layout-corrector-rico25-smoke
}

main "$@"
