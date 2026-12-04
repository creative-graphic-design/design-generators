#!/usr/bin/env bash
# @file models/layout-action/reproduce/generate-references.sh
# @brief Generate LayoutAction reference tensors for both released checkpoints.
# @description
#   Uses one selected CUDA device and writes references under the package cache.

set -Eeuo pipefail

# @description Generate the fixed-seed original-code reference sweep.
# @noargs
# @option --help Display usage without loading models or generating references.
# @example
#   bash models/layout-action/reproduce/generate-references.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/layout-action/reproduce/generate-references.sh\n'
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
  export CUDA_VISIBLE_DEVICES="$gpu_id"

  for dataset in rico publaynet; do
    uv run --locked --package layout-action --extra vendor \
      models/layout-action/scripts/generate_reference_outputs.py \
      --dataset "$dataset" \
      --asset-dir .cache/layout-action/original \
      --output-dir .cache/layout-action/references \
      --seed 42 \
      --eval-command all \
      --num-batches 2
  done
}

main "$@"
