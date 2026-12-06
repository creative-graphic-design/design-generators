#!/usr/bin/env bash
# @file models/layout-diffusion/reproduce/smoke-test-loading.sh
# @brief Smoke-test local LayoutDiffusion loading.
# @description
#   Loads both documented converted checkpoints through from_pretrained.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Load both converted dataset checkpoints.
# @noargs
# @option --help Display usage without loading checkpoints.
# @example
#   bash models/layout-diffusion/reproduce/smoke-test-loading.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/layout-diffusion/reproduce/smoke-test-loading.sh\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'This command takes no arguments.\n' >&2
    return 2
  fi

  uv run --package layout-diffusion models/layout-diffusion/scripts/smoke_from_pretrained.py \
    --path .cache/layout-diffusion/converted/layout-diffusion-rico25 \
    --path .cache/layout-diffusion/converted/layout-diffusion-publaynet
}

main "$@"
