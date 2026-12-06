#!/usr/bin/env bash
# @file models/layout-gpt/reproduce/get-assets.sh
# @brief Initialize the original LayoutGPT source.
# @description Prepare the prompt and NSR-1K files used by deterministic checks.
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Initialize the original source submodule.
# @noargs
# @option --help Display usage without initializing source assets.
# @example
#   bash models/layout-gpt/reproduce/get-assets.sh
main() {
  if [[ "${1:-}" == --help && $# -eq 1 ]]; then
    printf 'usage: bash models/layout-gpt/reproduce/get-assets.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'usage: bash models/layout-gpt/reproduce/get-assets.sh\n' >&2
    return 2
  fi

  git submodule update --init vendor/layout-gpt
}

main "$@"
