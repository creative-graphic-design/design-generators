#!/usr/bin/env bash
# @file models/posterllava/reproduce/generate-references.sh
# @brief Generate PosterLLaVA references with the original implementation.
# @description
#   Runs the gated QB-Poster reference recipe with a prepared vendor Python
#   environment and writes outputs under .cache/posterllava/reference. Use
#   Colab or another CUDA runtime with the upstream checkpoint and data ready.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../.."

# @description Run the original-code reference recipe on a selected CUDA device.
# @arg $1 string One CUDA device index or UUID.
# @arg $2 file Executable Python from the prepared PosterLLaVA vendor environment.
# @option --help Display usage without initializing the submodule or loading assets.
# @option --prepare-only Write the runner and metadata without loading the checkpoint or images.
# @example
#   bash models/posterllava/reproduce/generate-references.sh 0 .cache/posterllava/vendor-venv/bin/python
main() {
  if [[ "${1:-}" == --help ]]; then
    printf 'usage: bash models/posterllava/reproduce/generate-references.sh GPU VENDOR_PYTHON [--prepare-only]\n'
    printf '  GPU: one CUDA device index or UUID.\n'
    printf '  VENDOR_PYTHON: executable from the prepared vendor environment; relative paths use the repository root.\n'
    printf '  --prepare-only: write runner metadata without loading the checkpoint or images.\n'
    printf '  Runtime: Colab or another CUDA host with the upstream checkpoint and data available.\n'
    return 0
  fi

  if [[ ( $# -ne 2 && $# -ne 3 ) || -z "${1:-}" || "${1:-}" == *,* || -z "${2:-}" ]]; then
    printf 'Supply one CUDA device and the prepared vendor Python executable.\n' >&2
    return 2
  fi

  local -a prepare_args=()
  if [[ $# -eq 3 ]]; then
    if [[ "$3" != --prepare-only ]]; then
      printf 'The only optional argument is --prepare-only.\n' >&2
      return 2
    fi

    prepare_args+=(--prepare-only)
  fi

  local gpu="$1"
  local vendor_python="$2"
  if [[ ! -x "$vendor_python" ]]; then
    printf 'Vendor Python must be executable: %s\n' "$vendor_python" >&2
    return 2
  fi

  export CUDA_VISIBLE_DEVICES="$gpu"
  df -h /root
  git submodule update --init vendor/posterllava
  "$vendor_python" models/posterllava/scripts/generate_reference_outputs.py \
    --vendor-root ./vendor/posterllava \
    --model-path ./pretrained_model/posterllava_v0 \
    --json-file ./vendor/posterllava/data/qbposter/qbposter_val_instruct.json \
    --data-path ./vendor/posterllava/data \
    --output-dir ./.cache/posterllava/reference \
    --device "$gpu" \
    --seed 0 \
    --no-do-sample \
    "${prepare_args[@]}"
}

main "$@"
