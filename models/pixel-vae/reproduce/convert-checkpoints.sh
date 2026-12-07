#!/usr/bin/env bash

# @file models/pixel-vae/reproduce/convert-checkpoints.sh
# @brief Convert the deterministic untrained PixelVAE state or a local checkpoint.
# @description Writes the full model and the independently loadable encoder under the package cache.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Convert the default state or one supplied TensorFlow checkpoint prefix.
# @option --checkpoint CHECKPOINT_PREFIX Optional local original TensorFlow checkpoint prefix.
# @option --help Display usage without loading a checkpoint.
# @example
#   bash models/pixel-vae/reproduce/convert-checkpoints.sh
#   bash models/pixel-vae/reproduce/convert-checkpoints.sh --checkpoint .cache/pixel-vae/checkpoints/model.ckpt
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/pixel-vae/reproduce/convert-checkpoints.sh [--checkpoint CHECKPOINT_PREFIX]\n'
    return 0
  fi
  if [[ $# -ne 0 && ( $# -ne 2 || "$1" != --checkpoint || -z "$2" ) ]]; then
    printf 'Supply --checkpoint followed by one non-empty checkpoint prefix.\n' >&2
    return 2
  fi

  command=(
    uv run --package pixel-vae --extra vendor
    models/pixel-vae/scripts/convert_original_checkpoint.py
    --output-dir .cache/pixel-vae/converted
  )
  if [[ $# -eq 2 ]]; then
    command+=(--checkpoint "$2")
  fi

  CUDA_VISIBLE_DEVICES="" TF_ENABLE_ONEDNN_OPTS=0 "${command[@]}"
}

main "$@"
