#!/usr/bin/env bash
# @file models/coarse-to-fine/reproduce/generate-references.sh
# @brief Generate original-code Coarse-to-Fine references.
# @description
#   Runs the fixed dataset cases with the vendor model and selected CUDA device.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Generate both documented vendor-reference datasets.
# @arg $1 GPU_ID CUDA device index or UUID for this run.
# @option --help Display usage without loading models or generating references.
# @example
#   GPU_ID="${GPU_ID:?Set GPU_ID to one CUDA device index or UUID}"
#   bash models/coarse-to-fine/reproduce/generate-references.sh "$GPU_ID"
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/coarse-to-fine/reproduce/generate-references.sh "$GPU_ID"\n'
    return 0
  fi

  if [[ $# -ne 1 || -z "$1" || "$1" == *,* ]]; then
    printf 'Pass one GPU_ID device index or UUID.\n' >&2
    return 2
  fi

  local GPU_ID="$1"
  export CUDA_VISIBLE_DEVICES="$GPU_ID"

  uv run --package coarse-to-fine --extra vendor \
    models/coarse-to-fine/scripts/export_reference.py \
    --dataset rico25 \
    --checkpoint .cache/coarse-to-fine/original/ckpts/rico/checkpoint.pth.tar \
    --seed 0 \
    --batch-size 2 \
    --output-dir .cache/coarse-to-fine/reference/rico25

  uv run --package coarse-to-fine --extra vendor \
    models/coarse-to-fine/scripts/export_reference.py \
    --dataset publaynet \
    --checkpoint .cache/coarse-to-fine/original/ckpts/publaynet/checkpoint.pth.tar \
    --seed 0 \
    --batch-size 2 \
    --output-dir .cache/coarse-to-fine/reference/publaynet
}

main "$@"
