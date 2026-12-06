#!/usr/bin/env bash
# @file models/postero/reproduce/smoke-test-loading.sh
# @brief Smoke-test local PosterO configuration loading.
# @description
#   Saves and reloads prompt configuration with a deterministic fake provider.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Save, reload, and run the deterministic local smoke test.
# @noargs
# @option --help Display usage without loading the package.
# @example
#   bash models/postero/reproduce/smoke-test-loading.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/postero/reproduce/smoke-test-loading.sh\n'
    return 0
  fi
  if (($# != 0)); then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  uv run --package postero models/postero/scripts/smoke_from_pretrained.py \
    --work-dir .cache/postero/smoke
}

main "$@"
