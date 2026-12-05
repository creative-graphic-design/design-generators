#!/usr/bin/env bash
# @file models/layout-action/reproduce/get-assets.sh
# @brief Download or stage the original LayoutAction assets.
# @description
#   Writes the required checkpoint inventory under the repository cache.

set -Eeuo pipefail

# @description Download the original checkpoint files or stage them from a directory.
# @option --help Display usage without downloading or staging assets.
# @option --source-dir PATH Stage assets from an existing resource directory.
# @example
#   bash models/layout-action/reproduce/get-assets.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/layout-action/reproduce/get-assets.sh [--source-dir PATH]\n'
    printf 'Otherwise, network access is required to download the original assets.\n'
    return 0
  fi

  source_dir=""
  source_dir_requested=false
  if [[ $# -eq 2 && "${1:-}" == --source-dir ]]; then
    source_dir="$2"
    source_dir_requested=true
  elif [[ $# -ne 0 ]]; then
    printf 'usage: bash models/layout-action/reproduce/get-assets.sh [--source-dir PATH]\n' >&2
    return 2
  fi

  script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  cd -- "$script_dir/../../.."

  asset_args=(--output-dir .cache/layout-action/original)
  if [[ "$source_dir_requested" == true ]]; then
    if [[ ! -d "$source_dir" ]]; then
      printf '%s\n' '--source-dir must name an existing directory.' >&2
      return 2
    fi
    asset_args+=(--source-dir "$source_dir")
  else
    asset_args+=(--download)
  fi
  uv run --package layout-action --extra download \
    models/layout-action/scripts/download_original_assets.py \
    "${asset_args[@]}"
}

main "$@"
