#!/usr/bin/env bash
# @file models/birefnet-v2/reproduce/run-parity-checks.sh
# @brief Compare the converted model with the pinned upstream implementation.
# @description
#   Runs the fixed three-image CPU comparison and records per-image errors.
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run CPU parity for one checkpoint record.
# @arg $1 checkpoint record name
# @arg $2 source checkpoint path
# @arg $3 converted checkpoint directory
# @example
#   bash models/birefnet-v2/reproduce/run-parity-checks.sh dis5k_l .cache/birefnet-v2/source/BiRefNet-V2-DIS-epoch_32.pth .cache/birefnet-v2/converted/dis5k_l
main() {
  if [[ $# -ne 3 ]]; then
    printf 'Usage: %s CHECKPOINT_NAME CHECKPOINT_PATH CONVERTED_DIR\n' "$0" >&2
    return 2
  fi
  export PARITY_REQUIRE=1
  export BIREFNET_V2_VENDOR_ROOT=.cache/birefnet-v2/reference
  export BIREFNET_V2_CHECKPOINT_NAME="$1"
  export BIREFNET_V2_CHECKPOINT="$2"
  export BIREFNET_V2_CONVERTED="$3"
  export BIREFNET_V2_INPUTS=.cache/birefnet-v2/inputs
  export BIREFNET_V2_PARITY_OUTPUT=".cache/birefnet-v2/parity/$1.json"
  uv run --package birefnet-v2 --extra vendor --locked --with pytest pytest models/birefnet-v2/tests/vendor_parity -m vendor_parity -q
}

main "$@"
