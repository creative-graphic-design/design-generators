#!/usr/bin/env bash
# @file models/birefnet-v2/reproduce/generate-references.sh
# @brief Generate the deterministic BiRefNet-V2 parity inputs.
# @description
#   Writes three synthetic RGB images generated from committed fixed geometry.
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Generate fixed-size reference images for vendor parity.
# @noargs
# @example
#   bash models/birefnet-v2/reproduce/generate-references.sh
main() {
  uv run --package birefnet-v2 --extra vendor --locked \
    python models/birefnet-v2/scripts/create_parity_inputs.py \
    .cache/birefnet-v2/inputs
  sha256sum .cache/birefnet-v2/inputs/subject.png \
    .cache/birefnet-v2/inputs/fine-edges.png \
    .cache/birefnet-v2/inputs/clutter.png
}

main "$@"
