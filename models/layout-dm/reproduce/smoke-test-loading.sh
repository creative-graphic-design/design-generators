#!/usr/bin/env bash
# @file models/layout-dm/reproduce/smoke-test-loading.sh
# @brief Smoke-test loading both converted LayoutDM checkpoints.
# @description
#   Load both local Diffusers pipeline directories and run the existing
#   deterministic one-step smoke test.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Load both converted checkpoints with from_pretrained.
# @noargs
# @option --help Display usage without loading checkpoints.
# @example
#   bash models/layout-dm/reproduce/smoke-test-loading.sh
main() {
  if [[ "$#" -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/layout-dm/reproduce/smoke-test-loading.sh\n'
    return 0
  fi
  if [[ "$#" -ne 0 ]]; then
    printf 'This command takes no arguments. Use --help for usage.\n' >&2
    return 2
  fi

  uv run --locked --package layout-dm models/layout-dm/scripts/smoke_from_pretrained.py \
    --path .cache/layout-dm/converted/layoutdm-rico25 \
    --path .cache/layout-dm/converted/layoutdm-publaynet
}

main "$@"
