#!/usr/bin/env bash

# @file models/pixel-vae/reproduce/run-parity-checks.sh
# @brief Run the isolated PixelVAE CPU acceptance sequence.
# @description Delegates reference generation, Crello auditing, calibration, frozen limits, and held-out checks to the existing runner.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run the existing distinct-input CPU acceptance sequence.
# @noargs
# @option --help Display usage without running the acceptance sequence.
# @example
#   bash models/pixel-vae/reproduce/run-parity-checks.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/pixel-vae/reproduce/run-parity-checks.sh\n'
    printf 'PIXELVAE_PARITY_DIR defaults to a fresh directory named for the current commit.\n'
    printf 'An existing PIXELVAE_PARITY_DIR value is honored.\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'This step does not accept arguments.\n' >&2
    return 2
  fi

  export CUDA_VISIBLE_DEVICES=""
  if [[ -z "${PIXELVAE_PARITY_DIR:-}" ]]; then
    commit_sha="$(git rev-parse HEAD)"
    export PIXELVAE_PARITY_DIR=".cache/pixel-vae/parity/run-$commit_sha"
  fi

  exec bash models/pixel-vae/scripts/run_cpu_parity_acceptance.sh
}

main "$@"
