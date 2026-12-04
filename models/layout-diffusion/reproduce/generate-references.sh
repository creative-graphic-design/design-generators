#!/usr/bin/env bash
# @file models/layout-diffusion/reproduce/generate-references.sh
# @brief Generate original LayoutDiffusion references.
# @description
#   Generates both dataset references with the original implementation and seed 101.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Generate references for both supported datasets.
# @noargs
# @option --help Display usage without loading models or accessing assets.
# @example
#   bash models/layout-diffusion/reproduce/generate-references.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/layout-diffusion/reproduce/generate-references.sh\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'This command takes no arguments.\n' >&2
    return 2
  fi
  if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
    printf 'Set CUDA_VISIBLE_DEVICES to one CUDA device index.\n' >&2
    return 2
  fi

  uv run --locked --package layout-diffusion --extra vendor \
    --with spacy --with pyyaml --with sacremoses \
    models/layout-diffusion/scripts/generate_reference_outputs.py \
    --dataset all \
    --seed 101
}

main "$@"
