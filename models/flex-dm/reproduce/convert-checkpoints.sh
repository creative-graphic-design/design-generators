#!/usr/bin/env bash
# @file models/flex-dm/reproduce/convert-checkpoints.sh
# @brief Convert the released Flex-DM Crello and RICO checkpoints.
# @description
#   Writes both converted checkpoints from the downloaded original assets.
#   Requires one selected CUDA device in CUDA_VISIBLE_DEVICES.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Convert both documented released checkpoints.
# @noargs
# @option --help Display usage without loading checkpoints.
# @example
#   bash models/flex-dm/reproduce/convert-checkpoints.sh
main() {
  if [[ "${1:-}" == --help && $# -eq 1 ]]; then
    printf 'usage: bash models/flex-dm/reproduce/convert-checkpoints.sh\n'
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

  uv run --locked --no-sync --package flex-dm models/flex-dm/scripts/convert_original_checkpoint.py --dataset crello --variant ours-exp-ft --asset-dir .cache/flex-dm/original --output-dir .cache/flex-dm/converted/flex-dm-crello
  uv run --locked --no-sync --package flex-dm models/flex-dm/scripts/convert_original_checkpoint.py --dataset rico --variant ours-exp-ft --asset-dir .cache/flex-dm/original --output-dir .cache/flex-dm/converted/flex-dm-rico
}

main "$@"
