#!/usr/bin/env bash
# @file models/layout-corrector/reproduce/generate-references.sh
# @brief Generate the nested LayoutDM reference fixtures.
# @description
#   Runs both documented LayoutDM datasets with deterministic sampling on the selected CUDA device.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
cd -- "$repo_root"

# @description Generate LayoutDM references for both supported datasets.
# @arg $1 string One visible CUDA device index or UUID.
# @option --help Show usage without loading models or downloading assets.
# @example
#   bash models/layout-corrector/reproduce/generate-references.sh 0
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/layout-corrector/reproduce/generate-references.sh GPU\n'
    return 0
  fi

  if [[ $# -ne 1 || -z "$1" || "$1" == -* || "$1" == *,* ]]; then
    printf 'Supply exactly one CUDA device.\n' >&2
    return 2
  fi

  export CUDA_VISIBLE_DEVICES="$1"
  for dataset in rico25 publaynet; do
    uv run --package layout-dm --extra vendor models/layout-dm/scripts/generate_reference_outputs.py \
      --dataset "${dataset}" \
      --starter-dir .cache/layout-dm/original/download \
      --output-dir "models/layout-dm/tests/vendor_parity/fixtures/${dataset}" \
      --sampling deterministic \
      --seed 0 \
      --batch-size 1
  done
}

main "$@"
