#!/usr/bin/env bash
# @file models/basnet/reproduce/run-parity-checks.sh
# @brief Run BASNet and SmartText consumer parity checks.
# @description
#   Requires the staged references and converted checkpoints for both parity suites.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Compare BASNet saliency and its SmartText consumer against references.
# @noargs
# @option --help Display usage without loading models or references.
# @example
#   bash models/basnet/reproduce/run-parity-checks.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/basnet/reproduce/run-parity-checks.sh\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'usage: bash models/basnet/reproduce/run-parity-checks.sh\n' >&2
    return 2
  fi

  PARITY_REQUIRE=1 uv run --package basnet --with pytest --with pytest-cov pytest \
    models/basnet/tests/vendor_parity/test_basnet_parity.py \
    -m vendor_parity --no-cov
  PARITY_REQUIRE=1 uv run --package smarttext --with pytest --with pytest-cov pytest \
    models/smarttext/tests/vendor_parity/test_smarttext_parity.py \
    -m vendor_parity
}

main "$@"
