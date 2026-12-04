#!/usr/bin/env bash
# @file models/layout-flow/reproduce/generate-references.sh
# @brief Generate LayoutFlow reference tensors with the original implementation.
# @description
#   Uses the caller's CUDA_VISIBLE_DEVICES selection to run both released variants on deterministic inputs.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
cd -- "$repo_root"

# @description Generate references on the one CUDA device selected in CUDA_VISIBLE_DEVICES.
# @noargs
# @option --help Display usage without loading models or generating references.
# @example
#   bash models/layout-flow/reproduce/generate-references.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/layout-flow/reproduce/generate-references.sh\n'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf 'This script accepts no arguments.\n' >&2
    return 2
  fi

  if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
    printf 'Set CUDA_VISIBLE_DEVICES to exactly one CUDA device index or UUID.\n' >&2
    return 2
  fi

  uv run --locked --package layout-flow --extra vendor \
    models/layout-flow/scripts/generate_reference_outputs.py --dataset all
}

main "$@"
