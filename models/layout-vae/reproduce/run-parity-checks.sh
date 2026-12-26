#!/usr/bin/env bash
# @file models/layout-vae/reproduce/run-parity-checks.sh
# @brief Run required LayoutVAE vendor-parity checks.
# @description
#   Compares fixed-latent original and converted outputs on CPU and requires all assets.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Require the local reference, checkpoint, and original source assets.
# @noargs
# @option --help Display usage without starting pytest.
# @example
#   bash models/layout-vae/reproduce/run-parity-checks.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/layout-vae/reproduce/run-parity-checks.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'usage: bash models/layout-vae/reproduce/run-parity-checks.sh\n' >&2
    return 2
  fi

  local source_root="${LAYOUT_VAE_SOURCE_ROOT:-vendor/layout-generation-baselines/LayoutVAE}"
  if [[ ! -d "$source_root" ]]; then
    printf 'Source checkout does not exist: %s\n' "$source_root" >&2
    return 2
  fi

  LAYOUT_VAE_REFERENCE_DIR=.cache/layout-vae/reference \
    LAYOUT_VAE_CONVERTED_DIR=.cache/layout-vae/converted/layout-vae-publaynet \
    LAYOUT_VAE_SOURCE_ROOT="$source_root" \
    PARITY_REQUIRE=1 \
    uv run --package layout-vae --with pytest pytest \
    models/layout-vae/tests/vendor_parity -m vendor_parity
}

main "$@"
