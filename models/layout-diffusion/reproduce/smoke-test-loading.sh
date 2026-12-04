#!/usr/bin/env bash
# @file models/layout-diffusion/reproduce/smoke-test-loading.sh
# @brief Smoke-test both converted LayoutDiffusion pipelines.
# @description
#   Loads both converted pipelines and runs one denoising step for each.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Load and sample both converted pipelines.
# @noargs
# @option --help Display usage without loading pipelines.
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

  uv run --locked --package layout-diffusion \
    models/layout-diffusion/scripts/smoke_from_pretrained.py \
    --path .cache/layout-diffusion/converted/layout-diffusion-rico25 \
    --path .cache/layout-diffusion/converted/layout-diffusion-publaynet
}

main "$@"
