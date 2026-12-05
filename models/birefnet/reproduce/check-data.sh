#!/usr/bin/env bash
# @file models/birefnet/reproduce/check-data.sh
# @brief Create the fixed synthetic parity inputs.
# @description
#   Writes the three deterministic RGB inputs used by checkpoint comparisons.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Create the fixed parity inputs.
# @noargs
# @option --help Display usage without creating inputs.
# @example
#   bash models/birefnet/reproduce/check-data.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/birefnet/reproduce/check-data.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This step takes no arguments.\n' >&2
    return 2
  fi

  local inputs_dir="${BIREFNET_INPUTS_DIR:-}"
  if [[ -z "$inputs_dir" ]]; then
    printf 'Set BIREFNET_INPUTS_DIR to the inputs directory.\n' >&2
    return 2
  fi

  uv run --locked --package birefnet \
    models/birefnet/scripts/create_parity_inputs.py --output-dir "$inputs_dir"
}

main "$@"
