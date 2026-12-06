#!/usr/bin/env bash
# @file models/layout-diffusion/reproduce/generate-references.sh
# @brief Generate original LayoutDiffusion references.
# @description
#   Generates both dataset references with the original implementation and seed 101.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Generate references for both supported datasets.
# @arg GPU_ID CUDA device index visible to this process.
# @option --help Display usage without loading models or accessing assets.
# @example
#   bash models/layout-diffusion/reproduce/generate-references.sh "$GPU_ID"
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/layout-diffusion/reproduce/generate-references.sh GPU_ID\n'
    return 0
  fi
  if [[ $# -ne 1 || -z "$1" || "$1" == *,* ]]; then
    printf 'Pass one CUDA device index as GPU_ID.\n' >&2
    return 2
  fi
  export CUDA_VISIBLE_DEVICES="$1"

  uv run --package layout-diffusion --extra vendor \
    --with spacy --with pyyaml --with sacremoses \
    models/layout-diffusion/scripts/generate_reference_outputs.py \
    --dataset all \
    --seed 101
}

main "$@"
