#!/usr/bin/env bash
# @file models/flex-dm/reproduce/generate-references.sh
# @brief Generate Flex-DM forward references and TensorFlow layer probes.
# @description
#   Runs the fixed Crello and RICO task sweeps with TensorFlow TF32 disabled.
#   Requires one selected CUDA device in CUDA_VISIBLE_DEVICES.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Generate the documented Flex-DM reference outputs.
# @noargs
# @option --help Display usage without loading models or data.
# @example
#   bash models/flex-dm/reproduce/generate-references.sh
main() {
  if [[ "${1:-}" == --help && $# -eq 1 ]]; then
    printf 'usage: bash models/flex-dm/reproduce/generate-references.sh\n'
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

  uv run --locked --no-sync --package flex-dm models/flex-dm/scripts/generate_reference_outputs.py --dataset crello --variant ours-exp-ft --asset-dir .cache/flex-dm/original --output-dir .cache/flex-dm/goldens/crello-ours-exp-ft --seed 0 --tasks elem,pos,attr,img,txt --num-iter 1,4 --batch-size 1 --max-steps 1 --disable-tf32
  uv run --locked --no-sync --package flex-dm models/flex-dm/scripts/generate_reference_outputs.py --dataset rico --variant ours-exp-ft --asset-dir .cache/flex-dm/original --output-dir .cache/flex-dm/goldens/rico-ours-exp-ft --seed 0 --tasks elem,pos,attr --num-iter 1,4 --batch-size 1 --max-steps 1 --disable-tf32

  for task in elem pos attr img txt; do
    uv run --locked --no-sync --package flex-dm models/flex-dm/scripts/probe_layer_parity.py --mode export-vendor --dataset crello --task "$task" --probe-dir ".cache/flex-dm/probes/crello-$task" --disable-tf32
  done

  for task in elem pos attr; do
    uv run --locked --no-sync --package flex-dm models/flex-dm/scripts/probe_layer_parity.py --mode export-vendor --dataset rico --task "$task" --probe-dir ".cache/flex-dm/probes/rico-$task" --disable-tf32
  done
}

main "$@"
