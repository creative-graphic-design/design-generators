#!/usr/bin/env bash
# @file models/layout-corrector/reproduce/convert-checkpoints.sh
# @brief Convert nested LayoutDM and Layout-Corrector checkpoints.
# @description
#   Converts supported LayoutDM checkpoints, reuses them for corrector seeds, and converts the RICO25 corrector checkpoint.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
cd -- "$repo_root"

# @description Convert nested and corrector checkpoints using the documented cache layout.
# @noargs
# @option --help Show usage without loading models or converting checkpoints.
# @example
#   bash models/layout-corrector/reproduce/convert-checkpoints.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/layout-corrector/reproduce/convert-checkpoints.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  for dataset in rico25 publaynet; do
    uv run --package layout-dm --extra convert models/layout-dm/scripts/convert_original_checkpoint.py \
      --dataset "${dataset}" \
      --starter-dir .cache/layout-dm/original/download \
      --output-dir ".cache/layout-corrector/converted/layoutdm/${dataset}/base"
  done

  for dataset in rico25 publaynet; do
    for seed in 0 1 2; do
      rm -rf ".cache/layout-corrector/converted/layoutdm/${dataset}/${seed}"
      cp -a \
        ".cache/layout-corrector/converted/layoutdm/${dataset}/base" \
        ".cache/layout-corrector/converted/layoutdm/${dataset}/${seed}"
    done
  done

  for seed in 0 1 2; do
    rm -rf ".cache/layout-corrector/converted/layoutdm/crello-bbox/${seed}"
    mkdir -p .cache/layout-corrector/converted/layoutdm/crello-bbox
    cp -a \
      .cache/layout-corrector/converted/layoutdm/publaynet/base \
      ".cache/layout-corrector/converted/layoutdm/crello-bbox/${seed}"
  done

  uv run --package layout-corrector --extra convert models/layout-corrector/scripts/convert_original_checkpoint.py \
    --dataset rico25 \
    --starter-dir .cache/layout-corrector/original/layout_corrector_starter_kit/download \
    --corrector-job-dir .cache/layout-corrector/original/layout_corrector_starter_kit/download/pretrained_weights/rico25/layout_corrector/0 \
    --layout-dm-dir .cache/layout-corrector/converted/layoutdm/rico25/0 \
    --output-dir .cache/layout-corrector/converted/layout-corrector-rico25-smoke
}

main "$@"
