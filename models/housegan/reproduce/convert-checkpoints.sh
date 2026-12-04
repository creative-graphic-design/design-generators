#!/usr/bin/env bash
# @file models/housegan/reproduce/convert-checkpoints.sh
# @brief Convert the staged House-GAN checkpoint.
# @description
#   Converts the target D checkpoint at step 500000 to package files.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Convert the fixed target D checkpoint.
# @noargs
# @option --help Display usage without starting uv or loading a checkpoint.
# @example
#   bash models/housegan/reproduce/convert-checkpoints.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf '%s\n' 'usage: bash models/housegan/reproduce/convert-checkpoints.sh'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf '%s\n' 'This script accepts no arguments; use --help for usage.' >&2
    return 2
  fi

  uv run --locked --package housegan \
    models/housegan/scripts/convert_original_checkpoint.py \
      --checkpoint .cache/housegan/original/exp_demo_D_500000.pth \
      --target-set D \
      --checkpoint-step 500000 \
      --output-dir .cache/housegan/converted/housegan-floorplan-d
}

main "$@"
