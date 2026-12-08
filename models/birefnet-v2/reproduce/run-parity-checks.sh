#!/usr/bin/env bash
# @file models/birefnet-v2/reproduce/run-parity-checks.sh
# @brief Compare the converted model with the pinned upstream implementation.
# @description
#   Runs the fixed three-image CPU comparison and records per-image errors.
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run CPU parity on the pinned reference and converted checkpoint.
# @noargs
# @example
#   bash models/birefnet-v2/reproduce/run-parity-checks.sh
main() {
  uv run --package birefnet-v2 --extra vendor --locked \
    python models/birefnet-v2/scripts/run_vendor_parity.py \
    --vendor .cache/birefnet-v2/reference \
    --checkpoint .cache/birefnet-v2/source/BiRefNet-V2-DIS-epoch_32.pth \
    --converted .cache/birefnet-v2/converted/DIS5K \
    --inputs .cache/birefnet-v2/inputs/subject.png \
    .cache/birefnet-v2/inputs/fine-edges.png \
    .cache/birefnet-v2/inputs/clutter.png \
    --device cpu \
    --output .cache/birefnet-v2/parity.json
}

main "$@"
