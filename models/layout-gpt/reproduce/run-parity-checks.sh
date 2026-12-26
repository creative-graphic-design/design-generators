#!/usr/bin/env bash
# @file models/layout-gpt/reproduce/run-parity-checks.sh
# @brief Run LayoutGPT vendor parity tests.
# @description Compare deterministic package behavior with regenerated source goldens.
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run the deterministic vendor parity suite.
# @noargs
# @option --help Display usage without running tests.
# @example
#   bash models/layout-gpt/reproduce/run-parity-checks.sh
main() {
  if [[ "${1:-}" == --help && $# -eq 1 ]]; then
    printf 'usage: bash models/layout-gpt/reproduce/run-parity-checks.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'usage: bash models/layout-gpt/reproduce/run-parity-checks.sh\n' >&2
    return 2
  fi

  uv run --package layout-gpt --with pytest pytest models/layout-gpt/tests/vendor_parity -m vendor_parity
}

main "$@"
