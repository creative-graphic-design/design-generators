#!/usr/bin/env bash

# @file models/sawna/reproduce/run-parity-checks.sh
# @brief Compare SAWNA with the pinned Space implementation on all checkpoints.
# @description
#   Runs the coupled acceptance test once, including reference generation and
#   the package comparison for the three pinned base checkpoints.
set -Eeuo pipefail

# @description Run the pinned Space and package comparison for all three checkpoints.
# @arg $1 GPU_ID CUDA device identifier to expose to the acceptance test.
# @option --help Display usage without loading models or downloading assets.
# @example
#   GPU_ID=0
#   bash models/sawna/reproduce/run-parity-checks.sh "$GPU_ID"
main() {
    if [[ "$#" -eq 1 && "${1-}" == "--help" ]]; then
        printf 'Usage: bash models/sawna/reproduce/run-parity-checks.sh GPU_ID\n'
        return 0
    fi

    if [[ "$#" -ne 1 || -z "${1-}" || "${1-}" == *,* ]]; then
        printf 'Usage: bash models/sawna/reproduce/run-parity-checks.sh GPU_ID\n' >&2
        return 2
    fi

    export CUDA_VISIBLE_DEVICES="$1"

    local repo_root
    repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
    cd "$repo_root"

    export SAWNA_PARITY_OUTPUT_DIR="${SAWNA_PARITY_OUTPUT_DIR:-.cache/sawna/parity}"
    PARITY_REQUIRE=1 uv run --package sawna --locked \
        --with pytest==9.1.1 --with pytest-cov==7.1.0 \
        python -m pytest models/sawna/tests/vendor_parity/test_sawna_parity.py -q
}

main "$@"
