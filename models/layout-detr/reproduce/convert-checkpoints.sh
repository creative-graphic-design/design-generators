#!/usr/bin/env bash
# @file models/layout-detr/reproduce/convert-checkpoints.sh
# @brief Convert the original LayoutDETR checkpoint.
# @description
#   Strict conversion requires one CUDA device; partial conversion is diagnostic only.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Convert the released checkpoint strictly or for diagnostics.
# @arg $1 mode Optional mode: strict (default) or partial for debugging schema and loading smoke paths.
# @option --help Display usage without converting a checkpoint.
# @example
#   bash models/layout-detr/reproduce/convert-checkpoints.sh partial
main() {
  if [[ $# -gt 1 ]]; then
    printf 'usage: bash models/layout-detr/reproduce/convert-checkpoints.sh [strict|partial|--help]\n' >&2
    return 2
  fi

  case "${1:-strict}" in
    strict)
      if [[ ! "${CUDA_VISIBLE_DEVICES:-}" =~ ^[^,[:space:]]+$ ]]; then
        printf 'Set CUDA_VISIBLE_DEVICES to exactly one CUDA device index or UUID.\n' >&2
        return 2
      fi
      uv run --package layout-detr --extra vendor \
        models/layout-detr/scripts/convert_original_checkpoint.py \
        --vendor-root vendor/layout-detr \
        --checkpoint .cache/layout-detr/original/checkpoints/layoutdetr_ad_banner.pkl \
        --output-dir .cache/layout-detr/converted/layout-detr-ad-banner-strict
      ;;
    partial)
      uv run --package layout-detr --extra convert \
        models/layout-detr/scripts/convert_original_checkpoint.py \
        --vendor-root vendor/layout-detr \
        --checkpoint .cache/layout-detr/original/checkpoints/layoutdetr_ad_banner.pkl \
        --output-dir .cache/layout-detr/converted/layout-detr-ad-banner \
        --allow-partial
      ;;
    --help)
      printf 'usage: bash models/layout-detr/reproduce/convert-checkpoints.sh [strict|partial]\n'
      return 0
      ;;
    *)
      printf 'Unknown conversion mode: %s\n' "$1" >&2
      return 2
      ;;
  esac
}

main "$@"
