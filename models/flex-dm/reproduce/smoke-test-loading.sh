#!/usr/bin/env bash
# @file models/flex-dm/reproduce/smoke-test-loading.sh
# @brief Smoke-test local Flex-DM checkpoint loading.
# @description
#   Loads both converted checkpoints and runs one completion step for each.
#   Requires one selected CUDA device in CUDA_VISIBLE_DEVICES.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Load both converted checkpoints and run one completion step.
# @noargs
# @option --help Display usage without loading checkpoints.
# @example
#   bash models/flex-dm/reproduce/smoke-test-loading.sh
main() {
  if [[ "${1:-}" == --help && $# -eq 1 ]]; then
    printf 'usage: bash models/flex-dm/reproduce/smoke-test-loading.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This script does not accept arguments.\n' >&2
    return 2
  fi

  visible_gpu="${CUDA_VISIBLE_DEVICES:-}"
  if [[ -z "$visible_gpu" || "$visible_gpu" == *,* || "$visible_gpu" == -1 ]]; then
    printf 'Set CUDA_VISIBLE_DEVICES to one selected CUDA device.\n' >&2
    return 2
  fi

  export CUDA_VISIBLE_DEVICES="$visible_gpu"
  export NVIDIA_TF32_OVERRIDE=0

  uv run --locked --no-sync --package flex-dm models/flex-dm/scripts/smoke_from_pretrained.py --checkpoint-dir .cache/flex-dm/converted/flex-dm-crello
  uv run --locked --no-sync --package flex-dm models/flex-dm/scripts/smoke_from_pretrained.py --checkpoint-dir .cache/flex-dm/converted/flex-dm-rico
}

main "$@"
