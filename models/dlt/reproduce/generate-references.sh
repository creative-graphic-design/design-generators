#!/usr/bin/env bash
# @file models/dlt/reproduce/generate-references.sh
# @brief Record DLT PubLayNet reference-command metadata.
# @description
#   Writes metadata for the original invocation without running the vendor model.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Record metadata for the documented DLT reference command.
# @noargs
# @option --help Display usage without running commands.
# @example
#   CUDA_VISIBLE_DEVICES=0 bash models/dlt/reproduce/generate-references.sh
main() {
  if [[ "${1:-}" == --help && $# -eq 1 ]]; then
    printf 'usage: bash models/dlt/reproduce/generate-references.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This command takes no arguments.\n' >&2
    return 2
  fi

  if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
    printf 'Set CUDA_VISIBLE_DEVICES to exactly one device.\n' >&2
    return 2
  fi

  mkdir -p .cache/dlt/reference .cache/dlt/converted
  uv run --locked --package dlt --extra vendor \
    models/dlt/scripts/generate_vendor_reference.py \
    --config vendor/dlt/dlt/configs/remote/dlt_publaynet_config.py \
    --workdir dlt-publaynet \
    --epoch 799 \
    --condition all \
    --output-metadata .cache/dlt/reference/publaynet-all.json
}

main "$@"
