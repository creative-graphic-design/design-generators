#!/usr/bin/env bash
# @file models/structure-diffusion/reproduce/run-parity-checks.sh
# @brief Run StructureDiffusion's coupled CPU reference comparisons.
# @description Run the 64-pixel rehearsal and gated 512-pixel image comparison.
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Compare package behavior and images with the pinned reference.
# @noargs
# @option --help Display usage without loading the reference model.
# @example
#   bash models/structure-diffusion/reproduce/run-parity-checks.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/structure-diffusion/reproduce/run-parity-checks.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This command takes no arguments.\n' >&2
    return 2
  fi

  UV_NO_SYNC=1 PYTHONPATH=vendor/structured-diffusion-guidance \
    PARITY_REQUIRE=1 SDG_COMPARE_RESOLUTION=64 \
    uv run --package structure-diffusion pytest \
      models/structure-diffusion/tests/vendor_parity/test_cpu_image_parity.py \
      -m vendor_parity -vv -s

  UV_NO_SYNC=1 PYTHONPATH=vendor/structured-diffusion-guidance \
    PARITY_REQUIRE=1 SDG_COMPARE_RESOLUTION=512 \
    uv run --package structure-diffusion pytest \
      models/structure-diffusion/tests/vendor_parity/test_cpu_image_parity.py \
      -m vendor_parity -vv -s
}

main "$@"
