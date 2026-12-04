#!/usr/bin/env bash
# @file models/layout-flow/reproduce/smoke-test-loading.sh
# @brief Smoke-test loading both converted LayoutFlow checkpoints.
# @description
#   Loads each released pipeline and runs the existing short sample smoke test on the host CPU.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
cd -- "$repo_root"

# @description Load both released pipelines and run one short sample from each.
# @noargs
# @option --help Display usage without loading pipelines or running inference.
# @example
#   bash models/layout-flow/reproduce/smoke-test-loading.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/layout-flow/reproduce/smoke-test-loading.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  uv run --locked --package layout-flow \
    models/layout-flow/scripts/smoke_from_pretrained.py \
    --path .cache/layout-flow/converted/publaynet \
    --path .cache/layout-flow/converted/rico25
}

main "$@"
