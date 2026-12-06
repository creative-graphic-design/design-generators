#!/usr/bin/env bash
# @file models/layout-detr/reproduce/get-assets.sh
# @brief Download the original LayoutDETR assets.
# @description
#   Saves the released model and the selected optional assets under .cache/layout-detr/original.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Download the released model or an optional asset scope.
# @arg $1 scope Optional asset scope: up-detr or all; defaults to model.
# @option --help Display usage without downloading assets.
# @example
#   bash models/layout-detr/reproduce/get-assets.sh up-detr
main() {
  if [[ $# -gt 1 ]]; then
    printf 'usage: bash models/layout-detr/reproduce/get-assets.sh [up-detr|all|--help]\n' >&2
    return 2
  fi

  local -a include_args=(--include model)
  case "${1:-model}" in
    model)
      ;;
    up-detr)
      include_args=(--include model --include up-detr)
      ;;
    all)
      include_args=(--include all)
      ;;
    --help)
      printf 'usage: bash models/layout-detr/reproduce/get-assets.sh [up-detr|all]\n'
      return 0
      ;;
    *)
      printf 'Unknown asset scope: %s\n' "$1" >&2
      return 2
      ;;
  esac

  uv run --package layout-detr --extra download \
    models/layout-detr/scripts/download_original_assets.py \
    --output-dir .cache/layout-detr/original \
    "${include_args[@]}"
}

main "$@"
