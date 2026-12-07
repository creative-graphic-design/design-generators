#!/usr/bin/env bash
# @file models/lace/reproduce/generate-references.sh
# @brief Record LACE metadata for the available checkpoint families.
# @description
#   Writes metadata only; it does not generate original model reference outputs.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Record metadata for the two checkpoints in the public archive.
# @arg $1 string One visible CUDA device index or UUID.
# @option --help Display usage without recording metadata or loading models.
# @example
#   bash models/lace/reproduce/generate-references.sh "$GPU_ID"
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/lace/reproduce/generate-references.sh GPU_ID\n'
    return 0
  fi
  if [[ $# -ne 1 || -z "$1" || "$1" == *,* ]]; then
    printf 'Supply exactly one CUDA device index or UUID.\n' >&2
    return 2
  fi

  export CUDA_VISIBLE_DEVICES="$1"
  uv run --package lace models/lace/scripts/generate_reference.py \
    --dataset publaynet \
    --checkpoint .cache/lace/original/model/publaynet_best.pt \
    --output-dir .cache/lace/reference/publaynet \
    --seed 123
  uv run --package lace models/lace/scripts/generate_reference.py \
    --dataset rico25 \
    --checkpoint .cache/lace/original/model/rico25_best.pt \
    --output-dir .cache/lace/reference/rico25 \
    --seed 123
}

main "$@"
