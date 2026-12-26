#!/usr/bin/env bash
# @file models/layousyn/reproduce/run-parity-checks.sh
# @brief Run LayouSyn vendor parity checks.
# @description
#   Compares the converted package with saved original-code references on CUDA.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run all marked LayouSyn parity tests on one CUDA device.
# @noargs
# @option --help Display usage without importing models or loading assets.
# @example
#   bash models/layousyn/reproduce/run-parity-checks.sh
main() {
  if [[ $# -eq 1 && "$1" == "--help" ]]; then
    printf '%s\n' 'Usage: bash models/layousyn/reproduce/run-parity-checks.sh'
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

  LAYOUSYN_REFERENCE_DIR=.cache/layousyn/reference \
  LAYOUSYN_CONVERTED_DIR=.cache/layousyn/converted \
  CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" \
    uv run --package layousyn --with pytest pytest models/layousyn/tests -m vendor_parity -q
}

main "$@"
