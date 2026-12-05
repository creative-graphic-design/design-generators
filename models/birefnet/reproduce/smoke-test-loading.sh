#!/usr/bin/env bash
# @file models/birefnet/reproduce/smoke-test-loading.sh
# @brief Load every converted BiRefNet checkpoint.
# @description
#   Loads each saved model and image processor from the conversion output root.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Smoke-test every converted model and processor.
# @noargs
# @option --help Display usage without loading checkpoint files.
# @example
#   bash models/birefnet/reproduce/smoke-test-loading.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/birefnet/reproduce/smoke-test-loading.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This step takes no arguments.\n' >&2
    return 2
  fi

  local converted_root="${BIREFNET_CONVERTED_ROOT:-}"
  if [[ -z "$converted_root" ]]; then
    printf 'Set BIREFNET_CONVERTED_ROOT to the conversion output root.\n' >&2
    return 2
  fi

  uv run --locked --package birefnet \
    models/birefnet/scripts/smoke_all.py --converted-root "$converted_root"
}

main "$@"
