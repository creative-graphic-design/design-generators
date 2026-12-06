#!/usr/bin/env bash
# @file models/layoutformerpp/reproduce/get-assets.sh
# @brief Download the original LayoutFormer++ checkpoints and vocabularies.
# @description
#   Stores the public checkpoint sweep in the package cache. Needs network
#   access and several GB of local storage.

set -Eeuo pipefail

# @description Download the public checkpoint and vocabulary files.
# @noargs
# @example
#   bash models/layoutformerpp/reproduce/get-assets.sh
main() {
  if [[ $# -ne 0 ]]; then
    printf 'This script takes no arguments.\n' >&2
    return 2
  fi

  script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  cd -- "$script_dir/../../.."

  uv run --package layoutformerpp models/layoutformerpp/scripts/download_original.py \
    --output-dir .cache/layoutformerpp/original \
    --allow-pattern "ckpts/**/final_checkpoint.pth.tar" \
    --allow-pattern "ckpts/**/vocab.json"
}

main "$@"
