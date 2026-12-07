#!/usr/bin/env bash
# @file models/layout-detr/reproduce/generate-references.sh
# @brief Generate the original LayoutDETR reference tensors.
# @description
#   Runs the documented Lumber 2 case on the selected CUDA device.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Generate the fixed original-code reference case.
# @arg $1 GPU_ID CUDA device index or UUID for this run.
# @option --help Display usage without loading models or assets.
# @example
#   bash models/layout-detr/reproduce/generate-references.sh "$GPU_ID"
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/layout-detr/reproduce/generate-references.sh "$GPU_ID"\n'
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

  CUDA_VISIBLE_DEVICES="$1" uv run --package layout-detr --extra vendor \
    models/layout-detr/scripts/generate_reference_outputs.py \
    --vendor-root vendor/layout-detr \
    --checkpoint .cache/layout-detr/original/checkpoints/layoutdetr_ad_banner.pkl \
    --background 'vendor/layout-detr/examples/Lumber 2 [header]EVERYTHING 10% OFF[body text]Friends & Family Savings Event[button]SHOP NOW[disclaimer]CODE FRIEND10.jpg' \
    --texts 'EVERYTHING 10% OFF|Friends & Family Savings Event|SHOP NOW|CODE FRIEND10' \
    --labels 'header|body text|button|disclaimer / footnote' \
    --seed 0 \
    --output-dir .cache/layout-detr/reference/lumber2
}

main "$@"
