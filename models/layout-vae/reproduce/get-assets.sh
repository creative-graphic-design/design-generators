#!/usr/bin/env bash
# @file models/layout-vae/reproduce/get-assets.sh
# @brief Initialize the LayoutVAE source submodule.
# @description
#   Checks out the original source and its released LayoutVAE checkpoints.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Initialize the source submodule used by this package.
# @noargs
# @option --help Display usage without updating the submodule.
# @example
#   bash models/layout-vae/reproduce/get-assets.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/layout-vae/reproduce/get-assets.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'usage: bash models/layout-vae/reproduce/get-assets.sh\n' >&2
    return 2
  fi

  git submodule update --init vendor/layout-generation-baselines
}

main "$@"
