#!/usr/bin/env bash
# @file models/layout-action/reproduce/convert-checkpoints.sh
# @brief Convert the released RICO13 and PubLayNet checkpoints.
# @description
#   Writes both converted checkpoints under the repository cache.

set -Eeuo pipefail

# @description Convert both released LayoutAction checkpoints.
# @noargs
# @option --help Display usage without loading or converting checkpoints.
# @example
#   bash models/layout-action/reproduce/convert-checkpoints.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/layout-action/reproduce/convert-checkpoints.sh\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  cd -- "$script_dir/../../.."

  for dataset in rico publaynet; do
    output_name="$dataset"
    if [[ "$dataset" == rico ]]; then
      output_name=rico13
    fi
    uv run --locked --package layout-action --extra convert \
      models/layout-action/scripts/convert_original_checkpoint.py \
      --dataset "$dataset" \
      --checkpoint ".cache/layout-action/original/pretrained_model_resources/Ours/$dataset.pth" \
      --output-dir ".cache/layout-action/converted/layout-action-$output_name"
  done
}

main "$@"
