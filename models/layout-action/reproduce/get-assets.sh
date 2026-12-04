#!/usr/bin/env bash
# @file models/layout-action/reproduce/get-assets.sh
# @brief Download or stage the original LayoutAction assets.
# @description
#   Writes the required checkpoint inventory under the repository cache.

set -Eeuo pipefail

# @description Download or stage the original checkpoint files.
# @noargs
# @option --help Display usage without downloading or staging assets.
# @example
#   bash models/layout-action/reproduce/get-assets.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/layout-action/reproduce/get-assets.sh\n'
    printf 'Set ASSET_SOURCE_DIR to stage an existing resource directory.\n'
    printf 'Otherwise, network access is required to download the original assets.\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'This script accepts no arguments; use ASSET_SOURCE_DIR to stage assets.\n' >&2
    return 2
  fi

  script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  cd -- "$script_dir/../../.."

  asset_args=(--output-dir .cache/layout-action/original)
  if [[ -n "${ASSET_SOURCE_DIR:-}" ]]; then
    if [[ ! -d "$ASSET_SOURCE_DIR" ]]; then
      printf 'ASSET_SOURCE_DIR must name an existing directory.\n' >&2
      return 2
    fi
    asset_args+=(--source-dir "$ASSET_SOURCE_DIR")
  else
    asset_args+=(--download)
  fi
  uv run --locked --package layout-action --extra download \
    models/layout-action/scripts/download_original_assets.py \
    "${asset_args[@]}"
}

main "$@"
