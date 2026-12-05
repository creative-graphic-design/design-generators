#!/usr/bin/env bash
# @file models/cgb-dm/reproduce/convert-checkpoints.sh
# @brief Convert an existing CGB-DM training checkpoint.
# @description
#   Saves the PKU checkpoint as a local Diffusers pipeline.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Convert one existing PKU training checkpoint.
# @noargs
# @option --help Display usage without loading a checkpoint.
# @example
#   bash models/cgb-dm/reproduce/convert-checkpoints.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/cgb-dm/reproduce/convert-checkpoints.sh\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi
  local checkpoint_path=.cache/cgb-dm/checkpoints/example.ckpt
  if [[ ! -f "$checkpoint_path" ]]; then
    printf 'Checkpoint file does not exist: %s\n' "$checkpoint_path" >&2
    return 2
  fi

  uv run --package cgb-dm models/cgb-dm/scripts/convert_training_checkpoint.py \
    --checkpoint "$checkpoint_path" \
    --output-dir .cache/cgb-dm/converted/pku
}

main "$@"
