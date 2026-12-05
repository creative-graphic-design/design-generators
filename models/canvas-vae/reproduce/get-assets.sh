#!/usr/bin/env bash

# @file models/canvas-vae/reproduce/get-assets.sh
# @brief Download the RICO source archive.
# @description
#   Downloads and verifies RICO. The Crello data workflow obtains its archive
#   through the existing Crello data-check script.

set -Eeuo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."

# @description Download the RICO semantic-annotation archive.
# @noargs
# @option --help Show usage without downloading assets.
# @example
#   bash models/canvas-vae/reproduce/get-assets.sh
main() {
  if [[ "${1:-}" == --help && $# -eq 1 ]]; then
    printf 'usage: bash models/canvas-vae/reproduce/get-assets.sh\n'
    return 0
  fi
  if (($# != 0)); then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  uv run --locked --package canvas-vae models/canvas-vae/scripts/download_rico.py
}

main "$@"
