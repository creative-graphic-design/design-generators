#!/usr/bin/env bash
# @file models/layout-gpt/reproduce/smoke-test-loading.sh
# @brief Smoke-test LayoutGPT configuration loading.
# @description Reload the saved prompt configuration and check output conversion.
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Reload saved configuration and check layout output conversion.
# @noargs
# @option --help Display usage without loading configuration.
# @example
#   bash models/layout-gpt/reproduce/smoke-test-loading.sh
main() {
  if [[ "${1:-}" == --help && $# -eq 1 ]]; then
    printf 'usage: bash models/layout-gpt/reproduce/smoke-test-loading.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'usage: bash models/layout-gpt/reproduce/smoke-test-loading.sh\n' >&2
    return 2
  fi

  uv run --package layout-gpt models/layout-gpt/scripts/smoke_from_pretrained.py \
    --path .cache/layout-gpt/prompt-config
}

main "$@"
