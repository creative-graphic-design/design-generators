#!/usr/bin/env bash
# @file models/birefnet-v2/reproduce/get-assets.sh
# @brief Prepare the locked environment and fetch the pinned reference source.
# @description
#   Retrieves the original source revision without downloading model weights.
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Prepare the locked package environment and source assets.
# @noargs
# @example
#   bash models/birefnet-v2/reproduce/get-assets.sh
main() {
  local reference_dir=".cache/birefnet-v2/reference"
  local reference_revision="48156c6d3e6966f61755604aa681a423e2e68d49"
  mkdir -p "$reference_dir"
  git -C "$reference_dir" init
  if ! git -C "$reference_dir" remote get-url origin >/dev/null 2>&1; then
    git -C "$reference_dir" remote add origin https://github.com/ZhengPeng7/BiRefNet-V2.git
  fi
  git -C "$reference_dir" fetch --depth=1 origin "$reference_revision"
  git -C "$reference_dir" checkout --detach FETCH_HEAD

  uv lock
  uv lock --check
  uv sync --package birefnet-v2 --extra vendor --locked
}

main "$@"
