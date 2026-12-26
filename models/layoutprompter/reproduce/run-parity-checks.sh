#!/usr/bin/env bash
# @file models/layoutprompter/reproduce/run-parity-checks.sh
# @brief Run LayoutPrompter vendor parity checks.
# @description
#   Compares prompt bytes, selected exemplars, and parser outputs with vendor.

set -Eeuo pipefail

# @description Compare package fixtures with the original implementation.
# @noargs This script accepts no positional arguments.
# @option --help Print usage without running tests.
# @example
#   bash models/layoutprompter/reproduce/run-parity-checks.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/layoutprompter/reproduce/run-parity-checks.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This command accepts no arguments.\n' >&2
    return 2
  fi

  local script_dir
  script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  cd -- "$script_dir/../../.."
  uv run --package layoutprompter --with pytest \
    pytest models/layoutprompter/tests/vendor_parity -m vendor_parity
}

main "$@"
