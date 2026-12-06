#!/usr/bin/env bash
# @file models/layout-gpt/reproduce/generate-references.sh
# @brief Generate deterministic LayoutGPT reference data.
# @description Run the existing golden generator and write its inspectable output.
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run the deterministic reference generator.
# @noargs
# @option --vendor-root Use a repository-root-relative source path.
# @option --help Display usage without generating reference data.
# @example
#   bash models/layout-gpt/reproduce/generate-references.sh
main() {
  if [[ "${1:-}" == --help && $# -eq 1 ]]; then
    printf 'usage: bash models/layout-gpt/reproduce/generate-references.sh [--vendor-root PATH]\n'
    return 0
  fi

  local -a vendor_root_args=()
  if [[ $# -eq 2 && "$1" == --vendor-root && -n "$2" ]]; then
    vendor_root_args=(--vendor-root "$2")
  elif [[ $# -ne 0 ]]; then
    printf 'usage: bash models/layout-gpt/reproduce/generate-references.sh [--vendor-root PATH]\n' >&2
    return 2
  fi

  local output_path=.cache/layout-gpt/vendor-golden.json
  mkdir -p -- "$(dirname -- "$output_path")"
  uv run --package layout-gpt models/layout-gpt/scripts/generate_vendor_golden.py \
    --output "$output_path" "${vendor_root_args[@]+"${vendor_root_args[@]}"}"
}

main "$@"
