#!/usr/bin/env bash
# @file models/posterllava/reproduce/smoke-test-loading.sh
# @brief Smoke-test PosterLLaVA loading and generation.
# @description
#   Loads the upstream PosterLLaVA checkpoint and runs one image-conditioned
#   generation with the package pipeline. Use Colab or another CUDA runtime.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run the local loading smoke check on a selected CUDA device.
# @arg $1 string One CUDA device index or UUID.
# @arg $2 file Image path, absolute or relative to the repository root.
# @option --help Display usage without loading the checkpoint or image.
# @example
#   bash models/posterllava/reproduce/smoke-test-loading.sh 0 poster-background.png
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/posterllava/reproduce/smoke-test-loading.sh GPU IMAGE\n'
    printf '  GPU: one CUDA device index or UUID; the pipeline uses visible cuda:0.\n'
    printf '  IMAGE: file path, absolute or relative to the repository root.\n'
    printf '  Runtime: Colab or another CUDA host with the upstream checkpoint available.\n'
    return 0
  fi

  if [[ $# -ne 2 || -z "${1:-}" || "${1:-}" == *,* || -z "${2:-}" ]]; then
    printf 'Supply one CUDA device and an image path.\n' >&2
    return 2
  fi

  local gpu="$1"
  local image="$2"
  if [[ ! -f "$image" ]]; then
    printf 'Image file does not exist: %s\n' "$image" >&2
    return 2
  fi

  export CUDA_VISIBLE_DEVICES="$gpu"
  uv run --locked --package posterllava \
    models/posterllava/scripts/smoke_from_pretrained.py \
    --model-id posterllava/posterllava_v0 \
    --image "$image" \
    --num-elements 5 \
    --device cuda:0 \
    --max-new-tokens 128
}

main "$@"
