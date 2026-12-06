#!/usr/bin/env bash
# @file models/layoutprompter/reproduce/get-assets.sh
# @brief Initialize LayoutPrompter's original source.
# @description
#   Initializes the repository submodule used by reference and parity checks.

set -Eeuo pipefail

# @description Initialize the original LayoutPrompter source submodule.
# @noargs This script accepts no positional arguments.
# @option --help Print usage without initializing the source.
# @example
#   bash models/layoutprompter/reproduce/get-assets.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/layoutprompter/reproduce/get-assets.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This command accepts no arguments.\n' >&2
    return 2
  fi

  local script_dir
  script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  cd -- "$script_dir/../../.."
  git submodule update --init vendor/ms-layout-generation
}

main "$@"
