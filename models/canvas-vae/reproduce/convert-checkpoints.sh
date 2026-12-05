#!/usr/bin/env bash

# @file models/canvas-vae/reproduce/convert-checkpoints.sh
# @brief Convert the traced RICO TensorFlow checkpoint.
# @description
#   Converts the initial original-code checkpoint with the vocabulary from
#   the prepared RICO cache.

set -Eeuo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."

# @description Convert the fixed initial RICO checkpoint.
# @noargs
# @option --help Show usage without loading a checkpoint.
# @example
#   bash models/canvas-vae/reproduce/convert-checkpoints.sh
main() {
  if [[ "${1:-}" == --help && $# -eq 1 ]]; then
    printf 'usage: bash models/canvas-vae/reproduce/convert-checkpoints.sh\n'
    return 0
  fi
  if (($# != 0)); then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  uv run --locked --package canvas-vae --extra convert models/canvas-vae/scripts/convert_original_checkpoint.py --checkpoint .cache/canvas-vae/reference/trace/initial/initial.ckpt --vocabulary .cache/canvas-vae/original/data/rico/vocabulary.json --output-dir .cache/canvas-vae/converted/initial
}

main "$@"
