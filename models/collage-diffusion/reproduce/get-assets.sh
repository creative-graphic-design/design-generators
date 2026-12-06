#!/usr/bin/env bash
# @file models/collage-diffusion/reproduce/get-assets.sh
# @brief Download Collage Diffusion example assets for private comparisons.
# @description
#   Downloads the model repository's source-assets directory under the local cache.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "$BASH_SOURCE")" && pwd)"
cd -- "$script_dir/../../.."

# @description Download the archived example images and embeddings.
# @noargs
# @example
#   bash models/collage-diffusion/reproduce/get-assets.sh
main() {
  if [[ $# -ne 0 ]]; then
    printf '%s\n' 'This script accepts no arguments.' >&2
    return 2
  fi

  uv run --package collage-diffusion python -c '
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="creative-graphic-design/collage-diffusion",
    repo_type="model",
    allow_patterns="source-assets/**",
    local_dir=".cache/collage-diffusion",
)
'
}

main "$@"
