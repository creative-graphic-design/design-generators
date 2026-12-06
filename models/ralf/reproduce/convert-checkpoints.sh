#!/usr/bin/env bash
# @file models/ralf/reproduce/convert-checkpoints.sh
# @brief Convert the CGL and PKU RALF checkpoints.
# @description
#   Strictly converts all six conditions for both datasets into local folders.

set -Eeuo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd -- "$repo_root"

# @description Convert all documented dataset-condition checkpoints.
# @noargs
# @option --help Show usage without loading checkpoints or converting files.
# @example
#   bash models/ralf/reproduce/convert-checkpoints.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'Usage: bash models/ralf/reproduce/convert-checkpoints.sh\n'; return 0
  fi
  [[ $# -eq 0 ]] || { printf 'This command takes no arguments.\n' >&2; return 2; }

  local dataset suffix task job vendor_task output_dir
  local -a tasks=(unconditional label label_size completion refinement relation) args
  local -A vendor_tasks=(
    [unconditional]=uncond
    [label]=c
    [label_size]=chw
    [completion]=partial
    [refinement]=refinement
    [relation]=relation
  )
  for dataset in cgl pku; do
    if [[ "$dataset" == cgl ]]; then
      suffix=cgl
    else
      suffix=pku10
    fi

    for task in "${tasks[@]}"; do
      vendor_task="${vendor_tasks[$task]}"
      job="ralf_${vendor_task}_${suffix}"
      output_dir=".cache/ralf/converted/ralf-${dataset}-${task//_/-}-strict"
      args=(
        uv run --package ralf --extra vendor
        models/ralf/scripts/convert_original_checkpoint.py
        --job-dir ".cache/ralf/cache/training_logs/${job}"
        --checkpoint ".cache/ralf/cache/training_logs/${job}/gen_final_model.pt"
        --dataset "$dataset"
        --task "$task"
      )
      if [[ "$dataset" == cgl ]]; then
        args+=(--vocabulary-json .cache/ralf/cache/dataset/cgl/vocabulary.json)
      fi
      args+=(--output-dir "$output_dir")
      "${args[@]}"
    done
  done
}

main "$@"
