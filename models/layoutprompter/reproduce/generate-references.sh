#!/usr/bin/env bash
# @file models/layoutprompter/reproduce/generate-references.sh
# @brief Generate LayoutPrompter vendor reference data.
# @description
#   Runs the existing original-code fixtures and writes inspectable JSON.

set -Eeuo pipefail

# @description Generate the original prompt, selection, and parser references.
# @noargs This script accepts no positional arguments.
# @option --help Print usage without loading the original implementation.
# @example
#   bash models/layoutprompter/reproduce/generate-references.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/layoutprompter/reproduce/generate-references.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This command accepts no arguments.\n' >&2
    return 2
  fi

  local script_dir
  script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  cd -- "$script_dir/../../.."
  uv run --locked --package layoutprompter \
    models/layoutprompter/scripts/generate_vendor_golden.py \
    --output .cache/layoutprompter/vendor-golden.json
}

main "$@"
