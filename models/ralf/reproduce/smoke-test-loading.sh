#!/usr/bin/env bash
# @file models/ralf/reproduce/smoke-test-loading.sh
# @brief Smoke-test the converted CGL unconditional checkpoint.
# @description
#   Loads one local checkpoint and prints the generated layout output shapes.

set -Eeuo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd -- "$repo_root"

# @description Load one converted checkpoint and generate one smoke output.
# @noargs
# @option --help Show usage without loading the checkpoint.
# @example
#   bash models/ralf/reproduce/smoke-test-loading.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'Usage: bash models/ralf/reproduce/smoke-test-loading.sh\n'; return 0
  fi
  [[ $# -eq 0 ]] || { printf 'This command takes no arguments.\n' >&2; return 2; }

  uv run --package ralf python -c 'from ralf import RalfPipeline; pipe = RalfPipeline.from_pretrained(".cache/ralf/converted/ralf-cgl-unconditional-strict"); out = pipe(condition_type="unconditional", seed=0, top_k=5); print(pipe.config.vocab_size, out.bbox.shape, out.labels.shape, out.mask.shape)'
}

main "$@"
