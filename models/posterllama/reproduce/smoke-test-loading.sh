#!/usr/bin/env bash
# @file models/posterllama/reproduce/smoke-test-loading.sh
# @brief Smoke-test local PosterLlama artifact loading.
# @description
#   Loads the saved parser-test pipeline and prints its generated box shape.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Load the local artifact and run its deterministic parser smoke test.
# @noargs
# @option --help Display usage without starting uv or loading the artifact.
# @example
#   bash models/posterllama/reproduce/smoke-test-loading.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf '%s\n' 'usage: bash models/posterllama/reproduce/smoke-test-loading.sh'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf '%s\n' 'This script accepts no arguments; use --help for usage.' >&2
    return 2
  fi

  uv run --package posterllama \
    models/posterllama/scripts/smoke_from_pretrained.py \
      ./.cache/posterllama/converted
}

main "$@"
