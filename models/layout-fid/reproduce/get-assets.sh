#!/usr/bin/env bash
# @file models/layout-fid/reproduce/get-assets.sh
# @brief List the original artifacts required by the Layout-FID workflow.
# @description Show source locations and expected local paths without downloading assets.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
cd -- "$repo_root"

# @description Print source URLs and expected local artifact paths.
# @noargs
# @example
#   bash models/layout-fid/reproduce/get-assets.sh
main() {
  if [[ $# -ne 0 ]]; then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  CUDA_VISIBLE_DEVICES= UV_SYSTEM_CERTS=1 UV_PYTHON=3.11 uv run --package layout-fid \
    models/layout-fid/scripts/download_original.py
}

main "$@"
