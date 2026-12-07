#!/usr/bin/env bash
# @file models/posterllama/reproduce/run-parity-checks.sh
# @brief Run PosterLlama unit and prompt/parser parity checks.
# @description
#   Runs package tests, then compares five prompts and one parser result to source.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run ordinary package tests and gated original-source parity checks.
# @noargs
# @option --help Display usage without starting uv or running tests.
# @example
#   bash models/posterllama/reproduce/run-parity-checks.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf '%s\n' 'usage: bash models/posterllama/reproduce/run-parity-checks.sh'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf '%s\n' 'This script accepts no arguments; use --help for usage.' >&2
    return 2
  fi

  uv run --package posterllama \
    pytest models/posterllama/tests -m 'not vendor_parity and not integration'

  PARITY_REQUIRE=1 POSTERLLAMA_VENDOR_ROOT=./vendor/posterllama \
    uv run --package posterllama \
      pytest models/posterllama/tests/vendor_parity -m vendor_parity
}

main "$@"
