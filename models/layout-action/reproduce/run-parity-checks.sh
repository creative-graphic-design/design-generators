#!/usr/bin/env bash
# @file models/layout-action/reproduce/run-parity-checks.sh
# @brief Run LayoutAction original-implementation agreement checks.
# @description
#   Uses the selected CUDA device and the cached source assets and references.

set -Eeuo pipefail

# @description Compare both released checkpoints and all documented commands.
# @noargs
# @option --help Display usage without running parity checks.
# @example
#   bash models/layout-action/reproduce/run-parity-checks.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/layout-action/reproduce/run-parity-checks.sh\n'
    printf 'Set GPU_ID to one available CUDA device index or UUID.\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'This script accepts no arguments; set GPU_ID in the environment.\n' >&2
    return 2
  fi
  gpu_id="${GPU_ID:-}"
  if [[ -z "$gpu_id" || "$gpu_id" == *,* || "$gpu_id" == *[[:space:]]* ]]; then
    printf 'Set GPU_ID to exactly one available CUDA device index or UUID.\n' >&2
    return 2
  fi

  script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  cd -- "$script_dir/../../.."
  export LAYOUT_ACTION_VENDOR_ROOT=vendor/layout-action/LayoutAction
  export LAYOUT_ACTION_ASSET_DIR=.cache/layout-action/original
  export LAYOUT_ACTION_REFERENCE_DIR=.cache/layout-action/references
  export CUDA_VISIBLE_DEVICES="$gpu_id"

  uv run --package layout-action --with pytest pytest \
    models/layout-action/tests -m vendor_parity
}

main "$@"
