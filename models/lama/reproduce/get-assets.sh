#!/usr/bin/env bash
# @file models/lama/reproduce/get-assets.sh
# @brief Download the released LaMa checkpoint and test images.
# @description
#   Downloads and extracts the checkpoint and upstream image archive into the local cache.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Download the documented checkpoint and image archives.
# @noargs
# @option --help Display usage without downloading assets.
# @example
#   bash models/lama/reproduce/get-assets.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/lama/reproduce/get-assets.sh\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'This script takes no arguments.\n' >&2
    return 2
  fi

  mkdir -p .cache/lama/source .cache/lama/inputs
  curl -L https://huggingface.co/smartywu/big-lama/resolve/05cb2be7f8dbe6ca7c6e78f4fc827a4b2baaa4a9/big-lama.zip \
    -o .cache/lama/source/big-lama.zip
  unzip -q .cache/lama/source/big-lama.zip -d .cache/lama/source
  python -m pip install gdown
  gdown --folder 'https://drive.google.com/drive/folders/1B2x7eQDgecTL0oh3LSIBDGj0fTxs6Ips' \
    -O .cache/lama/inputs
  unzip -q .cache/lama/inputs/LaMa_test_images.zip -d .cache/lama/inputs
}

main "$@"
