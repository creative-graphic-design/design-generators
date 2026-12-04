#!/usr/bin/env bash
# @file models/layout-vae/reproduce/generate-references.sh
# @brief Generate fixed-latent outputs from the original LayoutVAE modules.
# @description
#   Uses CPU tensors and writes reference outputs under .cache/layout-vae/reference.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run the original LayoutVAE modules with fixed inputs.
# @noargs
# @option --help Display usage without loading source modules or checkpoints.
# @example
#   bash models/layout-vae/reproduce/generate-references.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/layout-vae/reproduce/generate-references.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'usage: bash models/layout-vae/reproduce/generate-references.sh\n' >&2
    return 2
  fi

  local source_root="${LAYOUT_VAE_SOURCE_ROOT:-vendor/layout-generation-baselines/LayoutVAE}"
  if [[ ! -d "$source_root" ]]; then
    printf 'Source checkout does not exist: %s\n' "$source_root" >&2
    return 2
  fi

  uv run --locked --package layout-vae models/layout-vae/scripts/save_reference_outputs.py \
    --source-root "$source_root" \
    --output-dir .cache/layout-vae/reference
}

main "$@"
