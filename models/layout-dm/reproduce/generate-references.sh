#!/usr/bin/env bash
# @file models/layout-dm/reproduce/generate-references.sh
# @brief Generate LayoutDM original-code reference fixtures.
# @description
#   Run both dataset cases on one selected CUDA device and write local parity
#   fixtures. This step requires Colab with a GPU runtime.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run the original LayoutDM reference sweep on the selected GPU.
# @arg $1 string One selected CUDA device index or UUID.
# @option --help Display usage without loading models or generating fixtures.
# @example
#   bash models/layout-dm/reproduce/generate-references.sh 0
main() {
  if [[ "$#" -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/layout-dm/reproduce/generate-references.sh GPU\n'
    return 0
  fi
  if [[ "$#" -ne 1 || -z "$1" || "$1" == *,* ]]; then
    printf 'Supply exactly one CUDA device index or UUID. Use --help for usage.\n' >&2
    return 2
  fi

  export CUDA_VISIBLE_DEVICES="$1"
  if ! uv run --locked --package layout-dm python -c \
    'import sys, torch; sys.exit(0 if torch.cuda.is_available() and torch.cuda.device_count() == 1 else 1)'; then
    printf 'The selected CUDA device is unavailable. Check GPU visibility before retrying.\n' >&2
    return 2
  fi

  uv run --locked --package layout-dm --extra vendor models/layout-dm/scripts/generate_reference_outputs.py \
    --dataset rico25 \
    --starter-dir .cache/layout-dm/original/download \
    --output-dir models/layout-dm/tests/vendor_parity/fixtures/rico25 \
    --sampling deterministic \
    --seed 0 \
    --batch-size 1
  uv run --locked --package layout-dm --extra vendor models/layout-dm/scripts/generate_reference_outputs.py \
    --dataset publaynet \
    --starter-dir .cache/layout-dm/original/download \
    --output-dir models/layout-dm/tests/vendor_parity/fixtures/publaynet \
    --sampling deterministic \
    --seed 0 \
    --batch-size 1
}

main "$@"
