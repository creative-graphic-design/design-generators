#!/usr/bin/env bash

# @file models/pixel-vae/reproduce/smoke-test-loading.sh
# @brief Run package tests and load the converted PixelVAE encoder.
# @description Runs the existing non-parity test suite, then checks the encoder artifact through from_pretrained.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run package tests and load the converted encoder artifact.
# @noargs
# @option --help Display usage without running tests or loading the model.
# @example
#   bash models/pixel-vae/reproduce/smoke-test-loading.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/pixel-vae/reproduce/smoke-test-loading.sh\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'This step does not accept arguments.\n' >&2
    return 2
  fi

  export CUDA_VISIBLE_DEVICES=""
  uv run --package pixel-vae --with pytest --with pytest-cov pytest \
    models/pixel-vae/tests -m "not vendor_parity and not integration" \
    --cov=pixel_vae --cov-report=term-missing --cov-fail-under=90
  uv run --package pixel-vae python -c \
    'from pixel_vae import PixelVAEEncoder; encoder = PixelVAEEncoder.from_pretrained(".cache/pixel-vae/converted/encoder"); print(encoder.config.latent_dim)'
}

main "$@"
