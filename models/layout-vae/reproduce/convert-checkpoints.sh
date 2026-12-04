#!/usr/bin/env bash
# @file models/layout-vae/reproduce/convert-checkpoints.sh
# @brief Convert the released LayoutVAE checkpoints.
# @description
#   Writes Transformers-compatible artifacts under .cache/layout-vae/converted.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Convert the released count and box checkpoints.
# @noargs
# @option --help Display usage without loading checkpoints.
# @example
#   bash models/layout-vae/reproduce/convert-checkpoints.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/layout-vae/reproduce/convert-checkpoints.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'usage: bash models/layout-vae/reproduce/convert-checkpoints.sh\n' >&2
    return 2
  fi

  local source_root="${LAYOUT_VAE_SOURCE_ROOT:-vendor/layout-generation-baselines/LayoutVAE}"
  if [[ ! -d "$source_root" ]]; then
    printf 'Source checkout does not exist: %s\n' "$source_root" >&2
    return 2
  fi

  uv run --locked --package layout-vae models/layout-vae/scripts/convert_original_checkpoint.py \
    --source-root "$source_root" \
    --output-dir .cache/layout-vae/converted/layout-vae-publaynet
}

main "$@"
