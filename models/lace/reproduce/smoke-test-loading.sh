#!/usr/bin/env bash
# @file models/lace/reproduce/smoke-test-loading.sh
# @brief Load both converted LACE checkpoints and sample layouts.
# @description
#   Runs the documented short CUDA smoke test for each converted pipeline.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Load and sample the two converted public checkpoints.
# @arg $1 string One visible CUDA device index or UUID.
# @option --help Display usage without loading checkpoints or sampling.
# @example
#   bash models/lace/reproduce/smoke-test-loading.sh "$GPU_ID"
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/lace/reproduce/smoke-test-loading.sh GPU_ID\n'
    return 0
  fi
  if [[ $# -ne 1 || -z "$1" || "$1" == *,* ]]; then
    printf 'Supply exactly one CUDA device index or UUID.\n' >&2
    return 2
  fi

  export CUDA_VISIBLE_DEVICES="$1"
  uv run --package lace models/lace/scripts/smoke_from_pretrained.py \
    --path .cache/lace/converted/lace-publaynet \
    --path .cache/lace/converted/lace-rico25 \
    --device cuda
}

main "$@"
