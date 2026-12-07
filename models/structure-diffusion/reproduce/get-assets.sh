#!/usr/bin/env bash
# @file models/structure-diffusion/reproduce/get-assets.sh
# @brief Initialize the pinned StructureDiffusion reference source.
# @description Set up the CPU environment and parser model in Prerequisites before running this command.
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Initialize the pinned reference submodule used by the parity checks.
# @noargs
# @option --help Display usage without downloading or initializing assets.
# @example
#   bash models/structure-diffusion/reproduce/get-assets.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/structure-diffusion/reproduce/get-assets.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This command takes no arguments.\n' >&2
    return 2
  fi

  git submodule update --init vendor/structured-diffusion-guidance
}

main "$@"
