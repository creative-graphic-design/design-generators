#!/usr/bin/env bash
# @file models/posterllava/reproduce/run-parity-checks.sh
# @brief Run PosterLLaVA vendor contract and reference checks.
# @description
#   Runs on CPU and checks prompt, tokenization, parsing, and image-preprocessing
#   contracts; full parity also requires the vendor source and reference JSON.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run both documented vendor parity commands.
# @noargs
# @option --help Display usage without initializing the submodule or running tests.
# @example
#   bash models/posterllava/reproduce/run-parity-checks.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/posterllava/reproduce/run-parity-checks.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This script does not accept arguments.\n' >&2
    return 2
  fi

  git submodule update --init vendor/posterllava
  PARITY_REQUIRE=1 uv run --package posterllava --with pytest pytest \
    models/posterllava/tests/vendor_parity \
    -m vendor_parity \
    -k cpu_prompt_token_parser_and_padding_contract
  PARITY_REQUIRE=1 uv run --package posterllava --with pytest pytest \
    models/posterllava/tests/vendor_parity \
    -m vendor_parity
}

main "$@"
