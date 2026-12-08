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
  export PARITY_REQUIRE=1
  export BIREFNET_V2_VENDOR_ROOT=.cache/birefnet-v2/reference
  export BIREFNET_V2_CHECKPOINT=.cache/birefnet-v2/source/BiRefNet-V2-DIS-epoch_32.pth
  export BIREFNET_V2_CONVERTED=.cache/birefnet-v2/converted/DIS5K
  export BIREFNET_V2_INPUTS=.cache/birefnet-v2/inputs
  export BIREFNET_V2_PARITY_OUTPUT=.cache/birefnet-v2/parity.json
  uv run --package birefnet-v2 --extra vendor --locked --with pytest pytest models/birefnet-v2/tests/vendor_parity -m vendor_parity -q
}

main "$@"
