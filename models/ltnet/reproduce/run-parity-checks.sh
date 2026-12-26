#!/usr/bin/env bash
# @file models/ltnet/reproduce/run-parity-checks.sh
# @brief Run the LT-Net vendor parity tests.
# @description
#   Compares both converted checkpoints with their original-code references.
# @arg $1 device Selected CUDA device ID; pass one non-empty value without commas.
# @example
#   bash models/ltnet/reproduce/run-parity-checks.sh "$GPU_ID"

set -Eeuo pipefail

if [[ $# -eq 1 && ${1-} == --help ]]; then printf 'Usage: bash models/ltnet/reproduce/run-parity-checks.sh "$GPU_ID"\n'; exit 0; fi
[[ $# -eq 1 && -n ${1-} && ${1-} != *,* ]] || { printf 'Usage: bash models/ltnet/reproduce/run-parity-checks.sh "$GPU_ID"\n' >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="$1"

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

uv run --package ltnet --with pytest pytest \
  models/ltnet/tests/vendor_parity -m vendor_parity -rs
