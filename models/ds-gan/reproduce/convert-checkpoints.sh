#!/usr/bin/env bash

# @file models/ds-gan/reproduce/convert-checkpoints.sh
# @brief Convert the released DS-GAN checkpoint to a pipeline directory.
# @description
#   Writes model, configuration, processor, and model-card files to the cache.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Convert the released DS-GAN checkpoint.
# @noargs
# @option --help Display usage without loading the checkpoint.
# @example
#   bash models/ds-gan/reproduce/convert-checkpoints.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf '%s\n' 'Usage: bash models/ds-gan/reproduce/convert-checkpoints.sh'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf '%s\n' 'This script accepts no arguments.' >&2
    return 2
  fi

  uv run --locked --package ds-gan \
    models/ds-gan/scripts/convert_original_checkpoint.py \
    --input-checkpoint .cache/ds-gan/original/DS-GAN-Epoch300.pth \
    --output-dir .cache/ds-gan/converted/ds-gan-pku-posterlayout
}

main "$@"
