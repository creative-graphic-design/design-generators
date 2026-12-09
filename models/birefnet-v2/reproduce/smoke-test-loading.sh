#!/usr/bin/env bash
# @file models/birefnet-v2/reproduce/smoke-test-loading.sh
# @brief Verify an exact save and reload cycle for the selected checkpoint.
# @description
#   Loads the model through Transformers and checks serialized weight identity.
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Save, reload, and compare the selected converted model weights.
# @arg $1 converted checkpoint directory
# @arg $2 round-trip output directory
# @example
#   bash models/birefnet-v2/reproduce/smoke-test-loading.sh .cache/birefnet-v2/converted/dis5k_l .cache/birefnet-v2/roundtrip/dis5k_l
main() {
  if [[ $# -ne 2 ]]; then
    printf 'Usage: %s CONVERTED_DIR ROUNDTRIP_DIR\n' "$0" >&2
    return 2
  fi
  uv run --package birefnet-v2 --locked models/birefnet-v2/scripts/check_checkpoint_roundtrip.py "$1" "$2"
}

main "$@"
