#!/usr/bin/env bash

# @file models/parse-then-place/reproduce/run-parity-checks.sh
# @brief Run exact RICO finetune stage-2 placement parity checks.
# @description Compares the package placement stage with the generated reference on one selected CUDA device.
set -Eeuo pipefail

usage() {
    printf 'Usage: bash models/parse-then-place/reproduce/run-parity-checks.sh GPU_ID\n'
}

# @description Run the existing marked stage-2 placement parity suite.
# @arg $1 GPU_ID CUDA-visible device selector for this run.
# @option --help Show this help message.
# @example
#   bash models/parse-then-place/reproduce/run-parity-checks.sh "$GPU_ID"
main() {
    if [[ $# -eq 1 && $1 == --help ]]; then
        usage
        return 0
    fi

    if [[ $# -ne 1 ]]; then
        usage >&2
        return 2
    fi

    if [[ -z $1 || $1 == *,* ]]; then
        usage >&2
        return 2
    fi

    local gpu_id script_dir repo_root
    gpu_id="$1"
    export CUDA_VISIBLE_DEVICES="$gpu_id"
    script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
    repo_root="$(cd -- "$script_dir/../../.." && pwd)"
    cd -- "$repo_root"
    PARSE_THEN_PLACE_ORIGINAL_ROOT=.cache/parse-then-place/assets \
        PARSE_THEN_PLACE_REFERENCE_DIR=.cache/parse-then-place/reference/rico-finetune \
        uv run --package parse-then-place --with pytest pytest models/parse-then-place/tests/vendor_parity -m vendor_parity
}

main "$@"
