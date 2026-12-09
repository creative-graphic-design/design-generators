#!/usr/bin/env bash
# @file models/birefnet-v2/reproduce/get-assets.sh
# @brief Prepare the locked environment and fetch the pinned inference assets.
# @description
#   Retrieves the original source revision and public DIS5K checkpoint.
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Prepare the locked package environment and source assets.
# @noargs
# @example
#   bash models/birefnet-v2/reproduce/get-assets.sh
main() {
  local reference_dir=".cache/birefnet-v2/reference"
  mkdir -p "$reference_dir"
  git -C "$reference_dir" init
  if ! git -C "$reference_dir" remote get-url origin >/dev/null 2>&1; then
    git -C "$reference_dir" remote add origin https://github.com/ZhengPeng7/BiRefNet-V2.git
  fi
  git -C "$reference_dir" fetch --depth=1 origin 48156c6d3e6966f61755604aa681a423e2e68d49
  git -C "$reference_dir" checkout --detach FETCH_HEAD

  mkdir -p .cache/birefnet-v2/source
  local checkpoint=".cache/birefnet-v2/source/BiRefNet-V2-DIS-epoch_32.pth"
  if [[ ! -f "$checkpoint" ]] || [[ "$(sha256sum "$checkpoint" | cut -d ' ' -f 1)" != "bde8ef14d1ba75c37da4fdd5fde27c5bd42539936e4694d01b39a441742cbea0" ]]; then
    curl --fail --location --retry 3 \
      https://github.com/ZhengPeng7/BiRefNet-V2/releases/download/weights/BiRefNet-V2-DIS-epoch_32.pth \
      --output "$checkpoint"
  fi

  uv lock
  uv lock --check
  uv sync --package birefnet-v2 --extra vendor --locked
}

main "$@"
