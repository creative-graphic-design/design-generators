#!/usr/bin/env bash
# @file models/layousyn/reproduce/smoke-test-loading.sh
# @brief Smoke-test the converted LayouSyn pipeline.
# @description
#   Loads the converted pipeline and reference embeddings on one CUDA device.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Load the converted pipeline and run one inference step.
# @noargs
# @option --help Display usage without loading the pipeline or reference tensors.
# @example
#   bash models/layousyn/reproduce/smoke-test-loading.sh
main() {
  if [[ $# -eq 1 && "$1" == "--help" ]]; then
    printf '%s\n' 'Usage: bash models/layousyn/reproduce/smoke-test-loading.sh'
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

  CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" uv run --locked --package layousyn models/layousyn/scripts/smoke_from_pretrained.py \
    --path .cache/layousyn/converted \
    --inputs .cache/layousyn/reference/inputs.pt \
    --device cuda
}

main "$@"
