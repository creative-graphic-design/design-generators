#!/usr/bin/env bash
# @file models/cgb-dm/reproduce/run-parity-checks.sh
# @brief Run the gated CGB-DM package and reference checks.
# @description
#   Compares staged package behavior with the original implementation on one GPU.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run the CGB-DM vendor parity suite with required evidence enabled.
# @noargs
# @option --help Display usage without installing dependencies or running checks.
# @example
#   bash models/cgb-dm/reproduce/run-parity-checks.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: GPU_ID=<device> bash models/cgb-dm/reproduce/run-parity-checks.sh\n'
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

  export PARITY_REQUIRE=1
  export CGB_DM_DATA_ROOT=.cache/cgb-dm/datasets/pku/split
  export CGB_DM_VENDOR_ORDER_MANIFEST=.cache/cgb-dm/reference/pku_posterlayout_train_manifest.json
  export CUDA_VISIBLE_DEVICES="$GPU_ID"
  uv run --package cgb-dm --extra vendor --with pytz --with pytest \
    pytest models/cgb-dm/tests/vendor_parity -m vendor_parity
}

main "$@"
