#!/usr/bin/env bash
# @file models/flex-dm/reproduce/get-assets.sh
# @brief Download Flex-DM assets and inspect the released checkpoints.
# @description
#   Gets both datasets and the released weights, then writes checkpoint inventories.
#   Requires one selected CUDA device in CUDA_VISIBLE_DEVICES.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Download and inspect the documented Flex-DM assets.
# @noargs
# @option --help Display usage without running downloads or inspections.
# @example
#   bash models/flex-dm/reproduce/get-assets.sh
main() {
  if [[ "${1:-}" == --help && $# -eq 1 ]]; then
    printf 'usage: bash models/flex-dm/reproduce/get-assets.sh\n'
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

  git submodule update --init vendor/flex-dm
  uv run --locked --no-sync --package flex-dm models/flex-dm/scripts/download_original_assets.py --output-dir .cache/flex-dm/original --dataset all --assets weights
  df -h .
  uv run --locked --no-sync --package flex-dm models/flex-dm/scripts/download_original_assets.py --output-dir .cache/flex-dm/original --dataset crello --assets data
  uv run --locked --no-sync --package flex-dm models/flex-dm/scripts/download_original_assets.py --output-dir .cache/flex-dm/original --dataset rico --assets data
  uv run --locked --no-sync --package flex-dm models/flex-dm/scripts/inspect_tf_checkpoint.py --job-dir .cache/flex-dm/original/weights/crello/crello/ours-exp-ft --output-json .cache/flex-dm/reports/crello-ours-exp-ft-tf-vars.json
  uv run --locked --no-sync --package flex-dm models/flex-dm/scripts/inspect_tf_checkpoint.py --job-dir .cache/flex-dm/original/weights/rico/rico/ours-exp-ft --output-json .cache/flex-dm/reports/rico-ours-exp-ft-tf-vars.json
}

main "$@"
