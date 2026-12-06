#!/usr/bin/env bash
# @file models/layout-fid/reproduce/smoke-test-loading.sh
# @brief Smoke-test local loading for both converted LayoutFlow evaluators.
# @description Load each converted evaluator and extract one feature vector.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
cd -- "$repo_root"

# @description Load each converted evaluator and extract one feature vector.
# @noargs
# @example
#   bash models/layout-fid/reproduce/smoke-test-loading.sh
main() {
  if [[ $# -ne 0 ]]; then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  uv run --package layout-fid \
    models/layout-fid/scripts/smoke_from_pretrained.py \
    --model-id .cache/layout-fid/converted/layout-fid-rico25-layoutflow
  uv run --package layout-fid \
    models/layout-fid/scripts/smoke_from_pretrained.py \
    --model-id .cache/layout-fid/converted/layout-fid-publaynet-layoutflow
}

main "$@"
