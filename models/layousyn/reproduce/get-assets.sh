#!/usr/bin/env bash
# @file models/layousyn/reproduce/get-assets.sh
# @brief Get the original Lay-Your-Scene assets.
# @description
#   Initializes the source submodule and records the downloaded snapshot path.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Download the source snapshot for conversion and parity.
# @noargs
# @option --help Display usage without initializing sources or downloading assets.
# @example
#   bash models/layousyn/reproduce/get-assets.sh
main() {
  if [[ $# -eq 1 && "$1" == "--help" ]]; then
    printf '%s\n' 'Usage: bash models/layousyn/reproduce/get-assets.sh'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf '%s\n' 'This step takes no arguments.' >&2
    return 2
  fi

  git submodule update --init vendor/lay-your-scene
  mkdir -p .cache/layousyn
  snapshot_dir="$(uv run --locked --package layousyn models/layousyn/scripts/download_original.py)"

  if [[ -z "$snapshot_dir" ]]; then
    printf '%s\n' 'The snapshot downloader returned an empty path.' >&2
    return 1
  fi

  printf '%s\n' "$snapshot_dir" > .cache/layousyn/snapshot_path
}

main "$@"
