#!/usr/bin/env bash
# @file models/tkg-dm/reproduce/run-parity-checks.sh
# @brief Run TKG-DM parity, loading, and package checks.
# @description
#   Runs the combined author-reference and package comparison once, then the
#   network-free package tests with configurable paths and fixed checkpoint cases.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run the GPU acceptance cases and the network-free package tests.
# @arg $1 GPU_ID One CUDA device index or UUID used for all acceptance cases.
# @option --help Display usage without running tests or downloading checkpoints.
# @example
#   bash models/tkg-dm/reproduce/run-parity-checks.sh "$GPU_ID"
main() {
  if [[ $# -eq 1 && "$1" == "--help" ]]; then
    printf 'usage: bash models/tkg-dm/reproduce/run-parity-checks.sh GPU_ID\n'
    return 0
  fi

  if [[ $# -ne 1 ]]; then
    printf 'Pass exactly one GPU_ID.\n' >&2
    return 2
  fi

  local GPU_ID="$1"
  if [[ -z "$GPU_ID" || "$GPU_ID" == *,* ]]; then
    printf 'GPU_ID must identify exactly one CUDA device.\n' >&2
    return 2
  fi

  export CUDA_VISIBLE_DEVICES="$GPU_ID"
  export PARITY_REQUIRE=1
  export TKG_DM_AUTHOR_REPO="${TKG_DM_AUTHOR_REPO:-${TMPDIR:-/tmp}/tkg-dm-author}"
  export TKG_DM_PARITY_OUTPUT_DIR="${TKG_DM_PARITY_OUTPUT_DIR:-${TMPDIR:-/tmp}/tkg-dm-parity-output}"

  UV_NO_CONFIG=1 UV_EXCLUDE_NEWER='7 days' uv run --package tkg-dm --with pytest --locked pytest \
    models/tkg-dm/tests/vendor_parity/test_tkg_dm_parity.py -s

  UV_NO_CONFIG=1 UV_EXCLUDE_NEWER='7 days' uv run --package tkg-dm --with pytest --with pytest-cov --locked pytest \
    models/tkg-dm/tests -m "not vendor_parity and not integration" \
    --cov=tkg_dm --cov-report=term-missing --cov-fail-under=90
}

main "$@"
