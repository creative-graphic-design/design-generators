#!/usr/bin/env bash
# @file models/cgb-dm/reproduce/generate-references.sh
# @brief Generate CGB-DM reference metadata.
# @description
#   Writes metadata and the PKU training source-order manifest on a selected GPU.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Generate the PKU source-order manifest and metadata.
# @noargs
# @option --help Display usage without loading models or downloading assets.
# @example
#   bash models/cgb-dm/reproduce/generate-references.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: GPU_ID=<device> bash models/cgb-dm/reproduce/generate-references.sh\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi
  if [[ -z "${GPU_ID:-}" || "$GPU_ID" == *,* ]]; then
    printf 'Set GPU_ID to exactly one CUDA device.\n' >&2
    return 2
  fi

  export CUDA_VISIBLE_DEVICES="$GPU_ID"
  uv run --locked --package cgb-dm models/cgb-dm/scripts/generate_reference_outputs.py \
    --dataset pku_posterlayout \
    --data-root .cache/cgb-dm/datasets/pku/split \
    --manifest-output .cache/cgb-dm/reference/pku_posterlayout_train_manifest.json
}

main "$@"
