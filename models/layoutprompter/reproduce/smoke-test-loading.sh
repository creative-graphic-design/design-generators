#!/usr/bin/env bash
# @file models/layoutprompter/reproduce/smoke-test-loading.sh
# @brief Smoke-test LayoutPrompter prompt configuration loading.
# @description
#   Saves and reloads the prompt configuration with the offline TestModel.

set -Eeuo pipefail

# @description Save and reload the prompt configuration with TestModel.
# @noargs This script accepts no positional arguments.
# @option --help Print usage without loading the package.
# @example
#   bash models/layoutprompter/reproduce/smoke-test-loading.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/layoutprompter/reproduce/smoke-test-loading.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This command accepts no arguments.\n' >&2
    return 2
  fi

  local script_dir
  script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  cd -- "$script_dir/../../.."
  uv run --locked --package layoutprompter \
    models/layoutprompter/scripts/smoke_from_pretrained.py \
    --path .cache/layoutprompter/prompt-config
}

main "$@"
