#!/usr/bin/env bash
# @file models/layout-dm/reproduce/convert-checkpoints.sh
# @brief Convert both original LayoutDM checkpoints.
# @description
#   Convert the RICO25 and PubLayNet starter checkpoints into local Diffusers
#   directories under .cache/layout-dm/converted/.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Convert both documented original checkpoint datasets.
# @noargs
# @option --help Display usage without converting checkpoints.
# @example
#   bash models/layout-dm/reproduce/convert-checkpoints.sh
main() {
  if [[ "$#" -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/layout-dm/reproduce/convert-checkpoints.sh\n'
    return 0
  fi
  if [[ "$#" -ne 0 ]]; then
    printf 'This command takes no arguments. Use --help for usage.\n' >&2
    return 2
  fi

  uv run --locked --package layout-dm --extra convert models/layout-dm/scripts/convert_original_checkpoint.py \
    --dataset rico25 \
    --starter-dir .cache/layout-dm/original/download \
    --output-dir .cache/layout-dm/converted/layoutdm-rico25
  uv run --locked --package layout-dm --extra convert models/layout-dm/scripts/convert_original_checkpoint.py \
    --dataset publaynet \
    --starter-dir .cache/layout-dm/original/download \
    --output-dir .cache/layout-dm/converted/layoutdm-publaynet
}

main "$@"
