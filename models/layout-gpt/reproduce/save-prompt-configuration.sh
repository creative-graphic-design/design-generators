#!/usr/bin/env bash
# @file models/layout-gpt/reproduce/save-prompt-configuration.sh
# @brief Save the LayoutGPT prompt configuration.
# @description Persist the prompt and parser configuration used at runtime.
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Save a prompt-only configuration.
# @noargs
# @option --help Display usage without saving configuration.
# @example
#   bash models/layout-gpt/reproduce/save-prompt-configuration.sh
main() {
  if [[ "${1:-}" == --help && $# -eq 1 ]]; then
    printf 'usage: bash models/layout-gpt/reproduce/save-prompt-configuration.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'usage: bash models/layout-gpt/reproduce/save-prompt-configuration.sh\n' >&2
    return 2
  fi

  uv run --package layout-gpt models/layout-gpt/scripts/save_prompt_config.py \
    --path .cache/layout-gpt/prompt-config
}

main "$@"
