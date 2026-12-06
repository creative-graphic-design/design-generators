#!/usr/bin/env bash
# @file models/mvanet/reproduce/get-assets.sh
# @brief Prepare the MVANet source and inference assets.
# @description
#   Initializes the pinned source and downloads the checkpoint and CC0 image.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Initialize the source checkout and download the fixed assets.
# @noargs
# @option --help Display usage without initializing source or downloading assets.
# @example
#   bash models/mvanet/reproduce/get-assets.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf '%s\n' 'usage: bash models/mvanet/reproduce/get-assets.sh'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf '%s\n' 'This script accepts no arguments; use --help for usage.' >&2
    return 2
  fi

  git submodule update --init models/mvanet/vendor/MVANet
  mkdir -p models/mvanet/.cache
  uv run --package mvanet --extra download gdown \
    --id 1_gabQXOF03MfXnf3EWDK1d_8wKiOemOv \
    -O models/mvanet/.cache/Model_80.pth
  curl -L \
    https://upload.wikimedia.org/wikipedia/commons/a/af/Image_of_a_forest.jpg \
    -o models/mvanet/.cache/natural_forest.jpg
}

main "$@"
