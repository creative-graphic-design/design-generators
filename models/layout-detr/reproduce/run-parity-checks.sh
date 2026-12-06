#!/usr/bin/env bash
# @file models/layout-detr/reproduce/run-parity-checks.sh
# @brief Run LayoutDETR's required vendor-parity checks.
# @description
#   Requires generated references and strict converted weights, and uses the selected CUDA device.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Compare strict converted outputs with the saved vendor reference.
# @noargs
# @option --help Display usage without running parity tests.
# @example
#   CUDA_VISIBLE_DEVICES=0 bash models/layout-detr/reproduce/run-parity-checks.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: CUDA_VISIBLE_DEVICES=GPU bash models/layout-detr/reproduce/run-parity-checks.sh\n'
    return 0
  fi

  [[ $# -eq 0 ]] || { printf 'Unexpected arguments: %s\n' "$*" >&2; return 2; }

  if [[ ! "${CUDA_VISIBLE_DEVICES:-}" =~ ^[^,[:space:]]+$ ]]; then
    printf 'Set CUDA_VISIBLE_DEVICES to exactly one CUDA device index or UUID.\n' >&2
    return 2
  fi

  PARITY_REQUIRE=1 \
    LAYOUT_DETR_VENDOR_ROOT=vendor/layout-detr \
    LAYOUT_DETR_CHECKPOINT=.cache/layout-detr/original/checkpoints/layoutdetr_ad_banner.pkl \
    LAYOUT_DETR_REFERENCE_DIR=.cache/layout-detr/reference/lumber2 \
    LAYOUT_DETR_CONVERTED_DIR=.cache/layout-detr/converted/layout-detr-ad-banner-strict \
    uv run --package layout-detr --extra vendor pytest \
    models/layout-detr/tests/vendor_parity -m vendor_parity --no-cov
}

main "$@"
