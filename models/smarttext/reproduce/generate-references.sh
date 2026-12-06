#!/usr/bin/env bash
# @file models/smarttext/reproduce/generate-references.sh
# @brief Generate SmartText references from the original implementation.
# @description
#   Runs the source shim and deterministic three-image vendor reference recipe on one GPU.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run the fixed SmartText vendor reference recipe on one visible GPU.
# @arg $1 GPU_ID One CUDA device index or UUID to expose for this command.
# @option --help Display usage without loading models or generating references.
# @example
#   bash models/smarttext/reproduce/generate-references.sh "$GPU_ID"
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/smarttext/reproduce/generate-references.sh GPU_ID\n'
    return 0
  fi

  if [[ $# -ne 1 || -z "${1:-}" || "$1" == *,* ]]; then
    printf 'Pass exactly one non-empty CUDA device index or UUID.\n' >&2
    return 2
  fi

  local GPU_ID="$1"
  export CUDA_VISIBLE_DEVICES="$GPU_ID"
  export OPENBLAS_NUM_THREADS=1
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1

  uv run --package smarttext --extra vendor models/smarttext/scripts/generate_reference_outputs.py \
    --vendor-dir vendor/smarttext \
    --smt-checkpoint .cache/smarttext/original/SMT.pth \
    --basnet-checkpoint .cache/smarttext/original/gdi-basnet.pth \
    --image-dir vendor/smarttext/test_data/SMT \
    --font vendor/smarttext/test_data/Fonts/verdanab.ttf \
    --output-dir .cache/smarttext/references \
    --seed 0 \
    --max-images 3
}

main "$@"
