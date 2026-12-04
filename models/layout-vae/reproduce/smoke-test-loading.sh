#!/usr/bin/env bash
# @file models/layout-vae/reproduce/smoke-test-loading.sh
# @brief Smoke-test local LayoutVAE loading and generation.
# @description
#   Loads the converted PubLayNet pipeline and prints its output shapes on CPU.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Load the converted pipeline and generate one labeled layout.
# @noargs
# @option --help Display usage without loading the converted checkpoint.
# @example
#   bash models/layout-vae/reproduce/smoke-test-loading.sh
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/layout-vae/reproduce/smoke-test-loading.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'usage: bash models/layout-vae/reproduce/smoke-test-loading.sh\n' >&2
    return 2
  fi

  uv run --locked --package layout-vae python -c 'from layout_vae import LayoutVAEPipeline; pipe = LayoutVAEPipeline.from_pretrained(".cache/layout-vae/converted/layout-vae-publaynet"); out = pipe(labels=[["text", "figure"]], seed=0); print(out.bbox.shape, out.labels.shape, out.mask.shape)'
}

main "$@"
