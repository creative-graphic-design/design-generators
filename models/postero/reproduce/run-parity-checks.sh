#!/usr/bin/env bash
# @file models/postero/reproduce/run-parity-checks.sh
# @brief Run PosterO's required vendor-parity checks.
# @description
#   Compares deterministic prompt, exemplar, parser, and retry behavior with the original implementation.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run the required deterministic vendor-parity suite.
# @noargs
# @option --help Display usage without running parity tests.
# @example
#   bash models/postero/reproduce/run-parity-checks.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/postero/reproduce/run-parity-checks.sh\n'
    return 0
  fi
  if (($# != 0)); then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  POSTERO_VENDOR_ROOT="${POSTERO_VENDOR_ROOT:-vendor/postero}" \
    PARITY_REQUIRE=1 uv run --package postero --extra vendor \
    pytest models/postero/tests/vendor_parity -m vendor_parity
}

main "$@"
