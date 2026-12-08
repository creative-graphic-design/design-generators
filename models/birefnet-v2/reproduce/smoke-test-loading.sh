#!/usr/bin/env bash
# @file models/birefnet-v2/reproduce/smoke-test-loading.sh
# @brief Verify an exact save and reload cycle for the converted checkpoint.
# @description
#   Loads the model through Transformers and checks serialized weight identity.
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Save, reload, and compare the converted model weights.
# @noargs
# @example
#   bash models/birefnet-v2/reproduce/smoke-test-loading.sh
main() {
  uv run --package birefnet-v2 --locked \
    python models/birefnet-v2/scripts/check_checkpoint_roundtrip.py \
    .cache/birefnet-v2/converted/DIS5K \
    .cache/birefnet-v2/roundtrip/DIS5K
}

main "$@"
