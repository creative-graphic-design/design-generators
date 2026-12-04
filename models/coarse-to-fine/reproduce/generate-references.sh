#!/usr/bin/env bash
# @file models/coarse-to-fine/reproduce/generate-references.sh
# @brief Generate original-code Coarse-to-Fine references.
# @description
#   Runs the fixed dataset cases with the vendor model and selected CUDA device.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Generate both documented vendor-reference datasets.
# @noargs
# @option --help Display usage without loading models or generating references.
# @example
#   bash models/coarse-to-fine/reproduce/generate-references.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/coarse-to-fine/reproduce/generate-references.sh GPU_ID\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This command takes no arguments.\n' >&2
    return 2
  fi

  if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
    printf 'Set CUDA_VISIBLE_DEVICES to one device index or UUID.\n' >&2
    return 2
  fi

  uv run --locked --package coarse-to-fine --extra vendor \
    models/coarse-to-fine/scripts/export_reference.py \
    --dataset rico25 \
    --checkpoint .cache/coarse-to-fine/original/ckpts/rico/checkpoint.pth.tar \
    --seed 0 \
    --batch-size 2 \
    --output-dir .cache/coarse-to-fine/reference/rico25

  uv run --locked --package coarse-to-fine --extra vendor \
    models/coarse-to-fine/scripts/export_reference.py \
    --dataset publaynet \
    --checkpoint .cache/coarse-to-fine/original/ckpts/publaynet/checkpoint.pth.tar \
    --seed 0 \
    --batch-size 2 \
    --output-dir .cache/coarse-to-fine/reference/publaynet
}

main "$@"
