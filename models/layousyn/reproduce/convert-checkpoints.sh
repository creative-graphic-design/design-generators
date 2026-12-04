#!/usr/bin/env bash
# @file models/layousyn/reproduce/convert-checkpoints.sh
# @brief Convert the original LayouSyn checkpoint.
# @description
#   Converts the GRIT checkpoint and configuration from the saved snapshot.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Convert the GRIT checkpoint from Get Assets.
# @noargs
# @option --help Display usage without loading or converting a checkpoint.
# @example
#   bash models/layousyn/reproduce/convert-checkpoints.sh
main() {
  if [[ $# -eq 1 && "$1" == "--help" ]]; then
    printf '%s\n' 'Usage: bash models/layousyn/reproduce/convert-checkpoints.sh'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf '%s\n' 'This step takes no arguments.' >&2
    return 2
  fi

  snapshot_path=.cache/layousyn/snapshot_path

  if [[ ! -s "$snapshot_path" ]]; then
    printf '%s\n' 'Run get-assets.sh before converting checkpoints.' >&2
    return 1
  fi

  IFS= read -r snapshot_dir < "$snapshot_path"
  if [[ -z "$snapshot_dir" ]]; then
    printf '%s\n' 'The saved snapshot path is empty.' >&2
    return 1
  fi

  uv run --locked --package layousyn models/layousyn/scripts/convert_checkpoint.py \
    --checkpoint-path "${snapshot_dir}/grit/model.pt" \
    --config-path "${snapshot_dir}/grit/config.json" \
    --output-dir .cache/layousyn/converted \
    --variant-name grit
}

main "$@"
