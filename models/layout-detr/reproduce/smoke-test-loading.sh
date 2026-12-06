#!/usr/bin/env bash
# @file models/layout-detr/reproduce/smoke-test-loading.sh
# @brief Smoke-test loading the strict LayoutDETR checkpoint.
# @description
#   Loads the converted pipeline locally and runs the existing short sample.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Load the converted pipeline and run its local smoke sample.
# @noargs
# @option --help Display usage without loading a pipeline or running inference.
# @example
#   bash models/layout-detr/reproduce/smoke-test-loading.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/layout-detr/reproduce/smoke-test-loading.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  uv run --package layout-detr \
    models/layout-detr/scripts/smoke_from_pretrained.py \
    --model-dir .cache/layout-detr/converted/layout-detr-ad-banner-strict
}

main "$@"
