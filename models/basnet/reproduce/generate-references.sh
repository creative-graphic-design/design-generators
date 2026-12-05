#!/usr/bin/env bash
# @file models/basnet/reproduce/generate-references.sh
# @brief Generate original BASNet saliency references.
# @description
#   Uses one visible CUDA device to generate the three documented SmartText cases.
#   Set GPU_ID or pass the selected device as the first argument.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Generate reference tensors with the original BASNet implementation.
# @arg $1 string One visible CUDA device index or UUID.
# @option --help Display usage without loading models or assets.
# @example
#   bash models/basnet/reproduce/generate-references.sh 0
#   GPU_ID=0 bash models/basnet/reproduce/generate-references.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: GPU_ID=GPU bash models/basnet/reproduce/generate-references.sh [GPU]\n'
    return 0
  fi
  local gpu_id="${1:-${GPU_ID-}}"
  if [[ $# -gt 1 || -z "$gpu_id" || "$gpu_id" == *,* ]]; then
    printf 'Supply exactly one CUDA device via GPU_ID or the first argument.\n' >&2
    return 2
  fi

  export CUDA_VISIBLE_DEVICES="$gpu_id"
  uv run --locked --package basnet --extra vendor \
    models/basnet/scripts/generate_reference_outputs.py \
    --vendor-dir vendor/smarttext \
    --checkpoint .cache/basnet/original/gdi-basnet.pth \
    --image-dir vendor/smarttext/test_data/SMT \
    --output-dir .cache/basnet/references \
    --max-images 3
}

main "$@"
