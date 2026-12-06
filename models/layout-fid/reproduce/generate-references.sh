#!/usr/bin/env bash
# @file models/layout-fid/reproduce/generate-references.sh
# @brief Generate a deterministic Layout-FID reference batch.
# @description Generate the fixed two-layout reference batch for parity debugging.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
cd -- "$repo_root"

# @description Write the CPU reference batch used for parity debugging.
# @noargs
# @example
#   bash models/layout-fid/reproduce/generate-references.sh
main() {
  if [[ $# -ne 0 ]]; then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  CUDA_VISIBLE_DEVICES= UV_SYSTEM_CERTS=1 UV_PYTHON=3.11 uv run --package layout-fid \
    models/layout-fid/scripts/generate_reference_outputs.py \
    --output .cache/layout-fid/references/tiny-layout-batch.pt
}

main "$@"
