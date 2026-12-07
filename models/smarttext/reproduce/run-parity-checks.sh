#!/usr/bin/env bash
# @file models/smarttext/reproduce/run-parity-checks.sh
# @brief Compare the converted SmartText consumer with saved vendor references.
# @description
#   Runs the deterministic same-device BASNet and SmartText consumer parity suite on one GPU.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run the fixed vendor-parity test suite on one visible GPU.
# @arg $1 GPU_ID One CUDA device index or UUID to expose for this command.
# @option --help Display usage without running tests or loading checkpoints.
# @example
#   bash models/smarttext/reproduce/run-parity-checks.sh "$GPU_ID"
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/smarttext/reproduce/run-parity-checks.sh GPU_ID\n'
    return 0
  fi

  if [[ $# -ne 1 || -z "${1:-}" || "$1" == *,* ]]; then
    printf 'Pass exactly one non-empty CUDA device index or UUID.\n' >&2
    return 2
  fi

  local GPU_ID="$1"
  export CUDA_VISIBLE_DEVICES="$GPU_ID"
  export OPENBLAS_NUM_THREADS=1
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1

  uv run --package smarttext --extra vendor --with pytest --with pytest-cov pytest \
    models/smarttext/tests/vendor_parity -m vendor_parity --no-cov
}

main "$@"
