#!/usr/bin/env bash

# @file models/canvas-vae/reproduce/generate-references.sh
# @brief Generate the original RICO references.
# @description
#   Runs the original TensorFlow reference workflow in the vendor environment
#   with TF32 disabled and no visible CUDA devices.

set -Eeuo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."

# @description Generate RICO preprocessing, trace and stream references.
# @noargs
# @option --help Show usage without loading the original model.
# @example
#   bash models/canvas-vae/reproduce/generate-references.sh
main() {
  if [[ "${1:-}" == --help && $# -eq 1 ]]; then
    printf 'usage: bash models/canvas-vae/reproduce/generate-references.sh\n'
    return 0
  fi
  if (($# != 0)); then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  export NVIDIA_TF32_OVERRIDE=0 CUDA_VISIBLE_DEVICES=""
  uv run --locked --package canvas-vae --extra vendor models/canvas-vae/scripts/generate_vendor_reference.py beam
  uv run --locked --package canvas-vae --extra vendor models/canvas-vae/scripts/generate_vendor_reference.py trace
  uv run --locked --package canvas-vae --extra vendor models/canvas-vae/scripts/generate_vendor_reference.py trace --output-dir .cache/canvas-vae/reference/trace-repeat
  uv run --locked --package canvas-vae --extra vendor models/canvas-vae/scripts/generate_vendor_reference.py stream
}

main "$@"
