#!/usr/bin/env bash

# @file models/layoutganpp/reproduce/run-parity-checks.sh
# @brief Run the LayoutGAN++ vendor-parity tests.
# @description Compare package outputs against the recorded vendor fixtures.
# @arg $GPU_ID string GPU index exposed as CUDA device 0 to the wrapped command.
# @example bash models/layoutganpp/reproduce/run-parity-checks.sh "$GPU_ID"

set -Eeuo pipefail

if [[ "${1-}" == "--help" && $# -eq 1 ]]; then printf 'Usage: bash %s "$GPU_ID"\n' "${BASH_SOURCE[0]}"; exit 0; fi
if [[ $# -ne 1 || -z "$1" || "$1" == *,* ]]; then printf 'Usage: bash %s "$GPU_ID"\n' "${BASH_SOURCE[0]}" >&2; exit 2; fi
GPU_ID="$1"
export CUDA_VISIBLE_DEVICES="$GPU_ID"

uv run --package layoutganpp pytest models/layoutganpp/tests/vendor_parity -m vendor_parity -q
