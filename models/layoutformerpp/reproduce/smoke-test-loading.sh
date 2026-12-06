#!/usr/bin/env bash
# @file models/layoutformerpp/reproduce/smoke-test-loading.sh
# @brief Load all converted LayoutFormer++ artifacts locally.
# @description
#   Checks all twelve dataset and task artifacts with from_pretrained. The
#   existing smoke runner loads local files and prints tokenizer metadata.

set -Eeuo pipefail

# @description Load each converted artifact from the local cache.
# @noargs
# @example
#   bash models/layoutformerpp/reproduce/smoke-test-loading.sh
main() {
  if [[ $# -ne 0 ]]; then
    printf 'This script takes no arguments.\n' >&2
    return 2
  fi

  script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  cd -- "$script_dir/../../.."

  uv run --package layoutformerpp models/layoutformerpp/scripts/smoke_from_pretrained.py \
    --path .cache/layoutformerpp/converted/rico_gen_t \
    --path .cache/layoutformerpp/converted/rico_gen_ts \
    --path .cache/layoutformerpp/converted/rico_gen_r \
    --path .cache/layoutformerpp/converted/rico_refinement \
    --path .cache/layoutformerpp/converted/rico_completion \
    --path .cache/layoutformerpp/converted/rico_ugen \
    --path .cache/layoutformerpp/converted/publaynet_gen_t \
    --path .cache/layoutformerpp/converted/publaynet_gen_ts \
    --path .cache/layoutformerpp/converted/publaynet_gen_r \
    --path .cache/layoutformerpp/converted/publaynet_refinement \
    --path .cache/layoutformerpp/converted/publaynet_completion \
    --path .cache/layoutformerpp/converted/publaynet_ugen
}

main "$@"
