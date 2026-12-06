#!/usr/bin/env bash

# @file models/pixel-vae/reproduce/get-assets.sh
# @brief Download and verify the private Crello v1 archive.
# @description Stores the pinned source archive under the repository cache for a standalone data audit.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Download and verify the pinned Crello v1 archive.
# @noargs
# @option --help Display usage without downloading or reading assets.
# @example
#   bash models/pixel-vae/reproduce/get-assets.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/pixel-vae/reproduce/get-assets.sh\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'This step does not accept arguments.\n' >&2
    return 2
  fi

  export CUDA_VISIBLE_DEVICES=""
  mkdir -p .cache/pixel-vae
  curl --fail --location \
    https://storage.googleapis.com/ailab-public/canvas-vae/crello-dataset-v1.zip \
    --output .cache/pixel-vae/crello-dataset-v1.zip
  test "$(stat -c %s .cache/pixel-vae/crello-dataset-v1.zip)" -eq 2989732284
  sha256sum .cache/pixel-vae/crello-dataset-v1.zip
}

main "$@"
