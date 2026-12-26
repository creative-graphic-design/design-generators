#!/usr/bin/env bash
# @file models/layoutformerpp/reproduce/run-parity-checks.sh
# @brief Run the LayoutFormer++ vendor parity suite.
# @description
#   Uses the selected CUDA device and cached source assets and checkpoints.

set -Eeuo pipefail

# @description Run all vendor parity cases with the selected CUDA device.
# @noargs
# @example
#   bash models/layoutformerpp/reproduce/run-parity-checks.sh
main() {
  if [[ $# -ne 0 ]]; then
    printf 'This script takes no arguments.\n' >&2
    return 2
  fi

  script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  cd -- "$script_dir/../../.."

  LAYOUTFORMERPP_ORIGINAL_DIR=.cache/layoutformerpp/original \
    uv run --package layoutformerpp --with pytest pytest \
    models/layoutformerpp/tests/vendor_parity \
    -m vendor_parity \
    -q
}

main "$@"
