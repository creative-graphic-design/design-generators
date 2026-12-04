#!/usr/bin/env bash
# @file models/layout-action/reproduce/smoke-test-loading.sh
# @brief Smoke-test both converted LayoutAction checkpoints.
# @description
#   Loads each local pipeline and generates one short greedy layout.

set -Eeuo pipefail

# @description Load and sample both declared public checkpoint variants.
# @noargs
# @option --help Display usage without loading checkpoints.
# @example
#   bash models/layout-action/reproduce/smoke-test-loading.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/layout-action/reproduce/smoke-test-loading.sh\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  cd -- "$script_dir/../../.."

  for checkpoint in layout-action-rico13 layout-action-publaynet; do
    uv run --locked --package layout-action \
      models/layout-action/scripts/smoke_from_pretrained.py \
      ".cache/layout-action/converted/$checkpoint"
  done
}

main "$@"
