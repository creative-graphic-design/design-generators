#!/usr/bin/env bash
# @file models/layousyn/reproduce/generate-references.sh
# @brief Generate original LayouSyn references.
# @description
#   Runs the original implementation with real text and concept embeddings.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Generate the fixed GRIT reference sample on one visible CUDA device.
# @noargs
# @option --help Display usage without loading models or downloading assets.
# @example
#   bash models/layousyn/reproduce/generate-references.sh
main() {
  if [[ $# -eq 1 && "$1" == "--help" ]]; then
    printf '%s\n' 'Usage: bash models/layousyn/reproduce/generate-references.sh'
    printf '%s\n' 'Set CUDA_VISIBLE_DEVICES to one available CUDA device first.'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf '%s\n' 'This step takes no arguments.' >&2
    return 2
  fi

  if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
    printf '%s\n' 'Set CUDA_VISIBLE_DEVICES to one available CUDA device.' >&2
    return 2
  fi

  snapshot_path=.cache/layousyn/snapshot_path

  if [[ ! -s "$snapshot_path" ]]; then
    printf '%s\n' 'Run get-assets.sh before generating references.' >&2
    return 1
  fi

  IFS= read -r snapshot_dir < "$snapshot_path"
  if [[ -z "$snapshot_dir" ]]; then
    printf '%s\n' 'The saved snapshot path is empty.' >&2
    return 1
  fi

  CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" uv run --locked --package layousyn --extra vendor models/layousyn/scripts/save_reference_outputs.py \
    --vendor-root vendor/lay-your-scene \
    --ckpt "${snapshot_dir}/grit/model.pt" \
    --ckpt-config "${snapshot_dir}/grit/config.json" \
    --output-dir .cache/layousyn/reference \
    --seed 0 \
    --caption "a person sitting on a bench" \
    --concept person \
    --concept bench \
    --cfg-scale 2.0 \
    --aspect-ratio 1.0 \
    --num-sampling-steps 40
}

main "$@"
