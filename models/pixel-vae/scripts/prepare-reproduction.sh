#!/usr/bin/env bash

# @file models/pixel-vae/scripts/prepare-reproduction.sh
# @brief Initialize PixelVAE's pinned source and CPU reproduction environment.
# @description Initializes the read-only CanvasVAE submodule and installs the package's vendor and parity extras.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Initialize the pinned source submodule and install reproduction dependencies.
# @noargs
# @option --help Display usage without initializing the submodule or environment.
# @example
#   bash models/pixel-vae/scripts/prepare-reproduction.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/pixel-vae/scripts/prepare-reproduction.sh\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'This step does not accept arguments.\n' >&2
    return 2
  fi

  export CUDA_VISIBLE_DEVICES=""
  git submodule update --init vendor/canvas-vae
  uv sync --package pixel-vae --extra vendor --extra parity
}

main "$@"
