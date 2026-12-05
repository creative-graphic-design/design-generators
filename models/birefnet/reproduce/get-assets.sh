#!/usr/bin/env bash
# @file models/birefnet/reproduce/get-assets.sh
# @brief Initialize the pinned BiRefNet source checkout.
# @description
#   Initializes the repository submodule used by reference comparisons.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Initialize the pinned source checkout.
# @noargs
# @option --help Display usage without initializing the source checkout.
# @example
#   bash models/birefnet/reproduce/get-assets.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/birefnet/reproduce/get-assets.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This step takes no arguments.\n' >&2
    return 2
  fi

  git submodule update --init vendor/birefnet
}

main "$@"
