#!/usr/bin/env bash

# @file models/parse-then-place/reproduce/convert-checkpoints.sh
# @brief Convert the RICO finetune parser and placement checkpoints.
# @description Saves both stages in the package pipeline format under the package cache.
set -Eeuo pipefail

usage() {
    printf 'Usage: bash models/parse-then-place/reproduce/convert-checkpoints.sh\n'
}

# @description Convert the stage-1 parser state and stage-2 placement checkpoint.
# @option --help Show this help message.
# @noargs
# @example
#   bash models/parse-then-place/reproduce/convert-checkpoints.sh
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
    uv run --package parse-then-place models/parse-then-place/scripts/convert_original_checkpoint.py \
        --original-root .cache/parse-then-place/assets \
        --dataset-name rico \
        --stage2-mode finetune \
        --parser-state-path .cache/parse-then-place/assets/ckpt/rico/stage1/pytorch_model.bin \
        --output-dir .cache/parse-then-place/converted/rico-finetune
}

main "$@"
