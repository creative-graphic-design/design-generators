#!/usr/bin/env bash
# @file models/posterllama/reproduce/generate-references.sh
# @brief Generate PosterLlama prompt and parser references.
# @description
#   Compares the original prompt templates and parser against package outputs.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Generate deterministic source-backed prompt and parser references.
# @noargs
# @option --help Display usage without starting uv or loading source files.
# @example
#   bash models/posterllama/reproduce/generate-references.sh
main() {
  if [[ $# -eq 1 && "$1" == --help ]]; then
    printf '%s\n' 'usage: bash models/posterllama/reproduce/generate-references.sh'
    return 0
  fi

  if [[ $# -ne 0 ]]; then
    printf '%s\n' 'This script accepts no arguments; use --help for usage.' >&2
    return 2
  fi

  uv run --package posterllama \
    models/posterllama/scripts/generate_prompt_parser_references.py \
      --source-root ./vendor/posterllama \
      --output-json ./.cache/posterllama/reference/prompt_parser.json
}

main "$@"
