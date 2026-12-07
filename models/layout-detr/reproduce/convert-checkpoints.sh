#!/usr/bin/env bash
# @file models/layout-detr/reproduce/convert-checkpoints.sh
# @brief Convert the original LayoutDETR checkpoint.
# @description
#   Strict conversion requires one CUDA device; partial conversion is diagnostic only.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Convert the released checkpoint strictly or for diagnostics.
# @arg $1 GPU_ID CUDA device index or UUID for this run.
# @option --partial Convert for diagnostics without strict schema validation or a GPU argument.
# @option --help Display usage without converting a checkpoint.
# @example
#   bash models/layout-detr/reproduce/convert-checkpoints.sh "$GPU_ID"
#   bash models/layout-detr/reproduce/convert-checkpoints.sh --partial
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/layout-detr/reproduce/convert-checkpoints.sh "$GPU_ID" | --partial\n'
    return 0
  fi

  if [[ "${1:-}" == --partial ]]; then
    if [[ $# -gt 1 ]]; then
      printf 'Unexpected arguments: %s\n' "${*:2}" >&2
      return 2
    fi

    uv run --package layout-detr --extra convert \
      models/layout-detr/scripts/convert_original_checkpoint.py \
      --vendor-root vendor/layout-detr \
      --checkpoint .cache/layout-detr/original/checkpoints/layoutdetr_ad_banner.pkl \
      --output-dir .cache/layout-detr/converted/layout-detr-ad-banner \
      --allow-partial
    return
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
    models/layout-detr/scripts/convert_original_checkpoint.py \
    --vendor-root vendor/layout-detr \
    --checkpoint .cache/layout-detr/original/checkpoints/layoutdetr_ad_banner.pkl \
    --output-dir .cache/layout-detr/converted/layout-detr-ad-banner-strict
}

main "$@"
