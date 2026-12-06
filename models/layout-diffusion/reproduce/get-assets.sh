#!/usr/bin/env bash
# @file models/layout-diffusion/reproduce/get-assets.sh
# @brief Download original LayoutDiffusion checkpoints.
# @description
#   Downloads original checkpoints to the documented local cache directory.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Download the original checkpoint files.
# @noargs
# @option --help Display usage without downloading assets.
# @example
#   bash models/layout-diffusion/reproduce/get-assets.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/layout-diffusion/reproduce/get-assets.sh\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'This command takes no arguments.\n' >&2
    return 2
  fi

  uv run --package layout-diffusion --extra download \
    models/layout-diffusion/scripts/download_original.py \
    --output-dir .cache/layout-diffusion/original
}

main "$@"
