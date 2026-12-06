#!/usr/bin/env bash

# @file models/pixel-vae/reproduce/check-data.sh
# @brief Audit the private Crello v1 archive and extract its TFRecords.
# @description Checks the pinned archive and every document image using the package audit utility.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Audit the pinned Crello v1 archive and extract its TFRecords.
# @noargs
# @option --help Display usage without starting the audit.
# @example
#   bash models/pixel-vae/reproduce/check-data.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/pixel-vae/reproduce/check-data.sh\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'This step does not accept arguments.\n' >&2
    return 2
  fi

  export CUDA_VISIBLE_DEVICES=""
  uv run --package pixel-vae --extra vendor \
    models/pixel-vae/scripts/audit_crello_png_dimensions.py \
    --archive .cache/pixel-vae/crello-dataset-v1.zip
}

main "$@"
