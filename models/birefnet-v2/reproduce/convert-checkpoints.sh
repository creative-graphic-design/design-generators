#!/usr/bin/env bash
# @file models/birefnet-v2/reproduce/convert-checkpoints.sh
# @brief Validate and convert the released DIS5K checkpoint.
# @description
#   Verifies the pinned checkpoint hash and all state-dictionary keys and shapes.
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Convert the released DINOv3-L DIS5K weights.
# @noargs
# @example
#   bash models/birefnet-v2/reproduce/convert-checkpoints.sh
main() {
  uv run --package birefnet-v2 --extra vendor --locked \
    python models/birefnet-v2/scripts/convert_checkpoint.py \
    .cache/birefnet-v2/converted/DIS5K
}

main "$@"
