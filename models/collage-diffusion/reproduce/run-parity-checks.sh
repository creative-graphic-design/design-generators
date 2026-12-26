#!/usr/bin/env bash
# @file models/collage-diffusion/reproduce/run-parity-checks.sh
# @brief Run Collage Diffusion CPU contract tests.
# @description
#   Runs the synthetic test suite without model assets or GPU access.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "$BASH_SOURCE")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run the CPU contract test suite without downloading model assets.
# @noargs
# @example
#   bash models/collage-diffusion/reproduce/run-parity-checks.sh
main() {
  if [[ $# -ne 0 ]]; then
    printf '%s\n' 'This script accepts no arguments.' >&2
    return 2
  fi

  uv run --package collage-diffusion --with pytest --with pytest-cov pytest \
    models/collage-diffusion/tests \
    -m "not vendor_parity and not integration" \
    --cov=collage_diffusion \
    --cov-report=term-missing
}

main "$@"
