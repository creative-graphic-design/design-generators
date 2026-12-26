#!/usr/bin/env bash
# @file models/flex-dm/reproduce/run-parity-checks.sh
# @brief Compare Flex-DM layer probes and run required parity checks.
# @description
#   Compares every documented task and requires all saved parity evidence.
#   Requires one selected CUDA device in CUDA_VISIBLE_DEVICES.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Compare probes and run the released-checkpoint parity checks.
# @noargs
# @option --help Display usage without running comparisons or tests.
# @example
#   bash models/flex-dm/reproduce/run-parity-checks.sh
main() {
  if [[ "${1:-}" == --help && $# -eq 1 ]]; then
    printf 'usage: bash models/flex-dm/reproduce/run-parity-checks.sh\n'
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

  for task in elem pos attr img txt; do
    uv run --locked --no-sync --package flex-dm models/flex-dm/scripts/probe_layer_parity.py --mode compare-torch --dataset crello --task "$task" --probe-dir ".cache/flex-dm/probes/crello-$task"
  done

  for task in elem pos attr; do
    uv run --locked --no-sync --package flex-dm models/flex-dm/scripts/probe_layer_parity.py --mode compare-torch --dataset rico --task "$task" --probe-dir ".cache/flex-dm/probes/rico-$task"
  done

  PARITY_REQUIRE=1 uv run --package flex-dm --locked --no-sync --group dev pytest models/flex-dm/tests/vendor_parity/test_flex_dm_parity.py -m vendor_parity
}

main "$@"
