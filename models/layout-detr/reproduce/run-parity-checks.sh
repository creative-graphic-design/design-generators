#!/usr/bin/env bash
# @file models/layout-detr/reproduce/run-parity-checks.sh
# @brief Run LayoutDETR's required vendor-parity checks.
# @description
#   Requires generated references and strict converted weights, and uses the selected CUDA device.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Compare strict converted outputs with the saved vendor reference.
# @arg $1 GPU_ID CUDA device index or UUID for this run.
# @option --help Display usage without running parity tests.
# @example
#   bash models/layout-detr/reproduce/run-parity-checks.sh "$GPU_ID"
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/layout-detr/reproduce/run-parity-checks.sh "$GPU_ID"\n'
    return 0
  fi

  if [[ $# -gt 1 ]]; then
    printf 'Unexpected arguments: %s\n' "$*" >&2
    return 2
  fi

  if [[ $# -ne 1 || -z "$1" || "$1" == *,* || "$1" =~ [[:space:]] ]]; then
    printf 'GPU_ID must be exactly one non-empty CUDA device index or UUID without commas or whitespace.\n' >&2
    return 2
  fi

  CUDA_VISIBLE_DEVICES="$1" \
    PARITY_REQUIRE=1 \
    LAYOUT_DETR_VENDOR_ROOT=vendor/layout-detr \
    LAYOUT_DETR_CHECKPOINT=.cache/layout-detr/original/checkpoints/layoutdetr_ad_banner.pkl \
    LAYOUT_DETR_REFERENCE_DIR=.cache/layout-detr/reference/lumber2 \
    LAYOUT_DETR_CONVERTED_DIR=.cache/layout-detr/converted/layout-detr-ad-banner-strict \
    uv run --package layout-detr --extra vendor --with pytest --with pytest-cov pytest \
    models/layout-detr/tests/vendor_parity -m vendor_parity --no-cov
}

main "$@"
