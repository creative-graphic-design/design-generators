#!/usr/bin/env bash

# @file models/parse-then-place/reproduce/get-assets.sh
# @brief Download the RICO finetune parser and placement assets.
# @description Writes the original checkpoint and test data under the package cache.
set -Eeuo pipefail

usage() {
    printf 'Usage: bash models/parse-then-place/reproduce/get-assets.sh\n'
}

# @description Download the documented RICO finetune asset set.
# @option --help Show this help message.
# @noargs
# @example
#   bash models/parse-then-place/reproduce/get-assets.sh
main() {
    if [[ $# -eq 1 && $1 == --help ]]; then
        usage
        return 0
    fi

    if [[ $# -ne 0 ]]; then
        usage >&2
        return 2
    fi

    local script_dir repo_root
    script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
    repo_root="$(cd -- "$script_dir/../../.." && pwd)"
    cd -- "$repo_root"
    uv run --package parse-then-place models/parse-then-place/scripts/download_original_assets.py \
        --output-dir .cache/parse-then-place/assets
}

main "$@"
