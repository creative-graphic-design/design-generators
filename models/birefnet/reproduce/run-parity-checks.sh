#!/usr/bin/env bash
# @file models/birefnet/reproduce/run-parity-checks.sh
# @brief Compare converted BiRefNet checkpoints with the pinned source.
# @description
#   Runs vendor parity and ordinary package tests on the fixed synthetic inputs.
#   The CPU comparison uses a High-RAM Colab runtime and the vendor extra.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run parity first, then the remaining package tests.
# @noargs
# @option --help Display usage without running tests or downloading checkpoints.
# @example
#   bash models/birefnet/reproduce/run-parity-checks.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/birefnet/reproduce/run-parity-checks.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This step takes no arguments.\n' >&2
    return 2
  fi

  local converted_root="${BIREFNET_CONVERTED_ROOT:-}"
  local inputs_dir="${BIREFNET_INPUTS_DIR:-}"
  local parity_output="${BIREFNET_PARITY_OUTPUT:-}"
  if [[ -z "$converted_root" || -z "$inputs_dir" || -z "$parity_output" ]]; then
    printf 'Set BIREFNET_CONVERTED_ROOT, BIREFNET_INPUTS_DIR, and BIREFNET_PARITY_OUTPUT.\n' >&2
    return 2
  fi

  export BIREFNET_VENDOR_REPO=vendor/birefnet
  export BIREFNET_CONVERTED_ROOT="$converted_root"
  export BIREFNET_INPUTS_DIR="$inputs_dir"
  export BIREFNET_PARITY_OUTPUT="$parity_output"

  uv run --locked --package birefnet --extra vendor --with pytest \
    pytest models/birefnet/tests/vendor_parity -m vendor_parity -q
  uv run --locked --package birefnet --extra vendor --with pytest \
    pytest models/birefnet/tests -m 'not vendor_parity' -q
}

main "$@"
