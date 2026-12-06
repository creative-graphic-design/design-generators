#!/usr/bin/env bash
# @file models/posterllama/reproduce/convert-checkpoints.sh
# @brief Create the local PosterLlama parser-test artifact.
# @description
#   Saves package metadata and a deterministic parser input from local assets.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Save a local parser-test pipeline from the supplied asset paths.
# @noargs
# @option --help Display usage without starting uv or inspecting checkpoints.
# @example
#   bash models/posterllama/reproduce/convert-checkpoints.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf '%s\n' 'usage: bash models/posterllama/reproduce/convert-checkpoints.sh'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf '%s\n' 'This script accepts no arguments; use --help for usage.' >&2
    return 2
  fi

  uv run --package posterllama \
    models/posterllama/scripts/convert_original_checkpoint.py \
      --checkpoint-path ./.cache/posterllama/original/pytorch_model.bin \
      --base-llm-path ./models/codeLlama-7b-hf \
      --output-dir ./.cache/posterllama/converted \
      --parser-smoke-text '<svg width="360" height="504"><rect data-category="text" x="10" y="20" width="100" height="40"/></svg>'
}

main "$@"
