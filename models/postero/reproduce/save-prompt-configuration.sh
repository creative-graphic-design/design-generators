#!/usr/bin/env bash
# @file models/postero/reproduce/save-prompt-configuration.sh
# @brief Save the PosterO prompt configuration.
# @description
#   Writes the documented local prompt configuration without calling a provider.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Save PosterO's prompt and parser configuration.
# @noargs
# @option --help Display usage without saving the configuration.
# @example
#   bash models/postero/reproduce/save-prompt-configuration.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/postero/reproduce/save-prompt-configuration.sh\n'
    return 0
  fi
  if (($# != 0)); then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  uv run --package postero models/postero/scripts/save_prompt_config.py \
    --output-dir .cache/postero/prompt-config
}

main "$@"
