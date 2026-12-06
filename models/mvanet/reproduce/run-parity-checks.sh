#!/usr/bin/env bash
# @file models/mvanet/reproduce/run-parity-checks.sh
# @brief Compare converted MVANet inference with the pinned source.
# @description
#   Runs the three-case CPU comparison and writes aggregate and case reports.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run the asset-backed three-case CPU parity comparison.
# @noargs
# @option --help Display usage without loading models or running comparisons.
# @example
#   bash models/mvanet/reproduce/run-parity-checks.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf '%s\n' 'usage: bash models/mvanet/reproduce/run-parity-checks.sh'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf '%s\n' 'This script accepts no arguments; use --help for usage.' >&2
    return 2
  fi

  export PARITY_REQUIRE=1
  export MVANET_PARITY_CHECKPOINT=models/mvanet/.cache/Model_80.pth
  export MVANET_PARITY_VENDOR_ROOT=models/mvanet/vendor/MVANet
  export MVANET_PARITY_MODEL_PATH=models/mvanet/.cache/converted
  export MVANET_PARITY_NATURAL_IMAGE=models/mvanet/.cache/natural_forest.jpg
  export MVANET_PARITY_RESULT=models/mvanet/.cache/parity.json
  uv run --package mvanet --with pytest --with ttach==0.0.3 \
    pytest models/mvanet/tests/vendor_parity -m vendor_parity -q
}

main "$@"
