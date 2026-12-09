#!/usr/bin/env bash
# @file models/birefnet-v2/reproduce/check-data.sh
# @brief Run checkpoint-free package tests in the locked environment.
# @description
#   Checks model, processor, conversion validation, and deterministic fixtures.
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run package tests without downloaded checkpoint assets.
# @noargs
# @example
#   bash models/birefnet-v2/reproduce/check-data.sh
main() {
  uv run --package birefnet-v2 --group dev --extra vendor --locked \
    python -m pytest models/birefnet-v2/tests -m 'not vendor_parity'
}

main "$@"
