#!/usr/bin/env bash
# @file models/postero/reproduce/generate-references.sh
# @brief Generate PosterO's deterministic reference metadata.
# @description
#   Runs the original implementation on deterministic records and writes golden metadata.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Generate prompt, exemplar, parser, and retry reference metadata.
# @noargs
# @option --help Display usage without running the reference generator.
# @example
#   bash models/postero/reproduce/generate-references.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/postero/reproduce/generate-references.sh\n'
    return 0
  fi
  if (($# != 0)); then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  POSTERO_VENDOR_ROOT="${POSTERO_VENDOR_ROOT:-vendor/postero}" \
    uv run --package postero --extra vendor models/postero/scripts/generate_vendor_golden.py
}

main "$@"
