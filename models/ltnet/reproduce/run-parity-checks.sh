#!/usr/bin/env bash
# @file models/ltnet/reproduce/run-parity-checks.sh
# @brief Run the LT-Net vendor parity tests.
# @description
#   Compares both converted checkpoints with their original-code references.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

uv run --package ltnet pytest \
  models/ltnet/tests/vendor_parity -m vendor_parity -rs
