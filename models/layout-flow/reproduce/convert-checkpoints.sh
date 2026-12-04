#!/usr/bin/env bash
# @file models/layout-flow/reproduce/convert-checkpoints.sh
# @brief Convert released LayoutFlow checkpoints and an optional trained checkpoint.
# @description
#   Writes the PubLayNet and RICO25 pipelines and can also convert one supplied trained Lightning checkpoint.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
cd -- "$repo_root"

# @description Convert both released checkpoints and an optional trained checkpoint.
# @arg $1 path Optional trained Lightning checkpoint, relative to the repository root.
# @option --help Display usage without loading checkpoints or writing pipelines.
# @example
#   bash models/layout-flow/reproduce/convert-checkpoints.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/layout-flow/reproduce/convert-checkpoints.sh [TRAINED_CHECKPOINT]\n'
    return 0
  fi

  if [[ $# -gt 1 ]]; then
    printf 'Supply at most one trained checkpoint path.\n' >&2
    return 2
  fi

  if [[ $# -eq 1 && ( -z "$1" || "$1" == -* ) ]]; then
    printf 'The trained checkpoint path must be nonempty and must not begin with a dash.\n' >&2
    return 2
  fi

  uv run --locked --package layout-flow --extra vendor \
    models/layout-flow/scripts/convert_original_checkpoint.py --dataset publaynet
  uv run --locked --package layout-flow --extra vendor \
    models/layout-flow/scripts/convert_original_checkpoint.py --dataset rico25

  if [[ $# -eq 1 ]]; then
    uv run --locked --package layout-flow \
      models/layout-flow/scripts/convert_original_checkpoint.py \
      --dataset rico25 \
      --checkpoint "$1" \
      --output-dir .cache/layout-flow/converted-trained/rico25
  fi
}

main "$@"
