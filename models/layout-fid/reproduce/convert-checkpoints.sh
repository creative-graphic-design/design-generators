#!/usr/bin/env bash
# @file models/layout-fid/reproduce/convert-checkpoints.sh
# @brief Convert the LayoutFlow RICO25 and PubLayNet evaluator checkpoints.
# @description Convert the source evaluator weights and reference statistics.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
cd -- "$repo_root"

# @description Convert both LayoutFlow checkpoints and their reference statistics.
# @noargs
# @example
#   bash models/layout-fid/reproduce/convert-checkpoints.sh
main() {
  if [[ $# -ne 0 ]]; then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  CUDA_VISIBLE_DEVICES= UV_SYSTEM_CERTS=1 UV_PYTHON=3.11 uv run --package layout-fid --extra vendor \
    models/layout-fid/scripts/convert_original_checkpoint.py \
    --source layoutflow \
    --dataset rico25 \
    --checkpoint vendor/layout-flow/pretrained/fid_rico.pth.tar \
    --stats-val vendor/layout-flow/pretrained/FIDNet_musig_val_rico.pt \
    --stats-test vendor/layout-flow/pretrained/FIDNet_musig_test_rico.pt \
    --output-dir .cache/layout-fid/converted/layout-fid-rico25-layoutflow
  CUDA_VISIBLE_DEVICES= UV_SYSTEM_CERTS=1 UV_PYTHON=3.11 uv run --package layout-fid --extra vendor \
    models/layout-fid/scripts/convert_original_checkpoint.py \
    --source layoutflow \
    --dataset publaynet \
    --checkpoint vendor/layout-flow/pretrained/fid_publaynet.pth.tar \
    --stats-val vendor/layout-flow/pretrained/FIDNet_musig_val_publaynet.pt \
    --stats-test vendor/layout-flow/pretrained/FIDNet_musig_test_publaynet.pt \
    --output-dir .cache/layout-fid/converted/layout-fid-publaynet-layoutflow
}

main "$@"
