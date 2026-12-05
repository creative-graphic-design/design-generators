#!/usr/bin/env bash
# @file models/basnet/reproduce/smoke-test-loading.sh
# @brief Smoke-test loading the converted BASNet model.
# @description
#   Loads the converted GDI model from its local Transformers directory.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Load the converted model from the documented output directory.
# @noargs
# @option --help Display usage without importing the model package.
# @example
#   bash models/basnet/reproduce/smoke-test-loading.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf 'usage: bash models/basnet/reproduce/smoke-test-loading.sh\n'
    return 0
  fi
  if [[ $# -ne 0 ]]; then
    printf 'usage: bash models/basnet/reproduce/smoke-test-loading.sh\n' >&2
    return 2
  fi

  uv run --locked --package basnet python -c \
    "from basnet import BASNetModel; BASNetModel.from_pretrained('.cache/basnet/converted/basnet-gdi')"
}

main "$@"
