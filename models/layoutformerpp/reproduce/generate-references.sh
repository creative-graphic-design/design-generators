#!/usr/bin/env bash
# @file models/layoutformerpp/reproduce/generate-references.sh
# @brief Write local LayoutFormer++ reference metadata.
# @description
#   Records all dataset and task combinations. This writes metadata only; it
#   does not execute the original model or generate reference tensors.

set -Eeuo pipefail

# @description Record metadata for every documented dataset and task.
# @noargs
# @example
#   bash models/layoutformerpp/reproduce/generate-references.sh
main() {
  if [[ $# -ne 0 ]]; then
    printf 'This script takes no arguments.\n' >&2
    return 2
  fi

  script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  cd -- "$script_dir/../../.."

  for dataset in rico publaynet; do
    for task in gen_t gen_ts gen_r refinement completion ugen; do
      uv run --package layoutformerpp models/layoutformerpp/scripts/export_reference.py \
        --dataset "$dataset" \
        --task "$task" \
        --seed 500 \
        --output-dir ".cache/layoutformerpp/reference/${dataset}_${task}"
    done
  done
}

main "$@"
