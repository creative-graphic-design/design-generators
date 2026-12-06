#!/usr/bin/env bash
# @file models/layoutformerpp/reproduce/convert-checkpoints.sh
# @brief Convert all public LayoutFormer++ checkpoints.
# @description
#   Converts the full dataset and task matrix. If a task vocabulary is absent,
#   the existing converter reconstructs it from dataset labels and the task.

set -Eeuo pipefail

# @description Convert each downloaded checkpoint to local Transformers files.
# @noargs
# @example
#   bash models/layoutformerpp/reproduce/convert-checkpoints.sh
main() {
  if [[ $# -ne 0 ]]; then
    printf 'This script takes no arguments.\n' >&2
    return 2
  fi

  script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  cd -- "$script_dir/../../.."

  for dataset in rico publaynet; do
    for task in gen_t gen_ts gen_r refinement completion ugen; do
      uv run --package layoutformerpp models/layoutformerpp/scripts/convert_checkpoint.py \
        --checkpoint ".cache/layoutformerpp/original/ckpts/${dataset}_${task}/final_checkpoint.pth.tar" \
        --dataset "$dataset" \
        --task "$task" \
        --output-dir ".cache/layoutformerpp/converted/${dataset}_${task}"
    done
  done
}

main "$@"
