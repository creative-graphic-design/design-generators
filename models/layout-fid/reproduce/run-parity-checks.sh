#!/usr/bin/env bash
# @file models/layout-fid/reproduce/run-parity-checks.sh
# @brief Run Layout-FID unit and original-implementation parity tests.
# @description Run ordinary package tests and gated original-source parity tests.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
cd -- "$repo_root"

# @description Run ordinary package tests followed by fail-closed vendor parity tests.
# @noargs
# @example
#   bash models/layout-fid/reproduce/run-parity-checks.sh
main() {
  if [[ $# -ne 0 ]]; then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  uv run --package layout-fid --with pytest pytest \
    models/layout-fid/tests -m "not vendor_parity"
  PARITY_REQUIRE=1 \
    uv run --package layout-fid --extra vendor --with pytest pytest \
    models/layout-fid/tests/vendor_parity \
    -m vendor_parity -rs
}

main "$@"
