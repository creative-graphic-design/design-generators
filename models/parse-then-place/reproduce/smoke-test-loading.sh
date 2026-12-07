#!/usr/bin/env bash

# @file models/parse-then-place/reproduce/smoke-test-loading.sh
# @brief Smoke-test loading the converted RICO finetune checkpoint.
# @description Loads the package pipeline and verifies both parser and placement stages.
set -Eeuo pipefail

usage() {
    printf 'Usage: bash models/parse-then-place/reproduce/smoke-test-loading.sh\n'
}

# @description Load the locally converted pipeline without downloading files.
# @option --help Show this help message.
# @noargs
# @example
#   bash models/parse-then-place/reproduce/smoke-test-loading.sh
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
    uv run --package parse-then-place models/parse-then-place/scripts/smoke_from_pretrained.py \
        --path .cache/parse-then-place/converted/rico-finetune
}

main "$@"
