#!/usr/bin/env bash

# @file models/parse-then-place/reproduce/generate-references.sh
# @brief Generate the fixed-seed RICO finetune placement reference.
# @description Runs the existing Transformers placement reference command on one selected CUDA device.
set -Eeuo pipefail

usage() {
    printf 'Usage: bash models/parse-then-place/reproduce/generate-references.sh GPU_ID\n'
}

# @description Generate one example of five stage-2 placement sequences.
# @arg $1 GPU_ID CUDA-visible device selector for this run.
# @option --help Show this help message.
# @example
#   bash models/parse-then-place/reproduce/generate-references.sh "$GPU_ID"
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
    uv run --package parse-then-place models/parse-then-place/scripts/generate_reference_outputs.py \
        --original-root .cache/parse-then-place/assets \
        --dataset-name rico \
        --stage2-mode finetune \
        --seed 42 \
        --num-examples 1 \
        --output-dir .cache/parse-then-place/reference/rico-finetune
}

main "$@"
