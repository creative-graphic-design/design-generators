#!/usr/bin/env bash
# @file models/ralf/reproduce/get-assets.sh
# @brief Download and unpack the original RALF cache bundle.
# @description
#   Writes the cache, archive, and manifest under the repository-local cache.

set -Eeuo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd -- "$repo_root"

# @description Download and register the original cache bundle.
# @noargs
# @option --help Show usage without downloading or unpacking assets.
# @example
#   bash models/ralf/reproduce/get-assets.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'Usage: bash models/ralf/reproduce/get-assets.sh\n'; return 0
  fi
  [[ $# -eq 0 ]] || { printf 'This command takes no arguments.\n' >&2; return 2; }

  uv run --package ralf --extra download models/ralf/scripts/download_original_assets.py \
    --cache-dir .cache/ralf/cache \
    --zip-path .cache/ralf/cache.zip \
    --manifest .cache/ralf/cache_manifest.json \
    --download \
    --unzip
}

main "$@"
