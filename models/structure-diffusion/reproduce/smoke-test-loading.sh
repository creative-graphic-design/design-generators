#!/usr/bin/env bash
# @file models/structure-diffusion/reproduce/smoke-test-loading.sh
# @brief Smoke-test the local StructureDiffusion pipeline round trip.
# @description Reload the tiny randomly initialized pipeline from local files.
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run the tiny local save_pretrained/from_pretrained test.
# @noargs
# @option --help Display usage without running pytest.
# @example
#   bash models/structure-diffusion/reproduce/smoke-test-loading.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/structure-diffusion/reproduce/smoke-test-loading.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This command takes no arguments.\n' >&2
    return 2
  fi

  UV_NO_SYNC=1 uv run --package structure-diffusion --with pytest pytest \
    models/structure-diffusion/tests/test_pipeline_structure_diffusion.py::test_pipeline_save_pretrained_from_pretrained_round_trip -q
}

main "$@"
