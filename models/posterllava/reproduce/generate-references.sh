#!/usr/bin/env bash
# @file models/posterllava/reproduce/generate-references.sh
# @brief Generate PosterLLaVA references with the original implementation.
# @description
#   Runs the gated QB-Poster reference recipe with a prepared vendor Python
#   environment and writes outputs under .cache/posterllava/reference.
#   Requires one CUDA GPU and at least 35 GB free on /root before download; the
#   checkpoint is about 24.9 GiB and the workflow keeps 10 GB free afterward.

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
    printf '  Runtime: one CUDA GPU with the upstream checkpoint and data available.\n'
    printf '  Disk: at least 35 GB free on /root before download; keep 10 GB free afterward.\n'
    printf '  Checkpoint size: about 24.9 GiB.\n'
    return 0
  fi

  if [[ ( $# -ne 2 && $# -ne 3 ) || -z "${1:-}" || "${1:-}" == *,* || -z "${2:-}" ]]; then
    printf 'Supply one CUDA device and the prepared vendor Python executable.\n' >&2
    return 2
  fi

  local -a command_args
  if [[ $# -eq 3 ]]; then
    if [[ "$3" != --prepare-only ]]; then
      printf 'The only optional argument is --prepare-only.\n' >&2
      return 2
    fi
  fi

  local gpu="$1"
  local vendor_python="$2"
  if [[ ! -x "$vendor_python" ]]; then
    printf 'Vendor Python must be executable: %s\n' "$vendor_python" >&2
    return 2
  fi

  command_args=(
    "$vendor_python"
    models/posterllava/scripts/generate_reference_outputs.py
    --vendor-root ./vendor/posterllava
    --model-path ./pretrained_model/posterllava_v0
    --json-file ./vendor/posterllava/data/qbposter/qbposter_val_instruct.json
    --data-path ./vendor/posterllava/data
    --output-dir ./.cache/posterllava/reference
    --device "$gpu"
    --seed 0
    --no-do-sample
  )
  if [[ $# -eq 3 ]]; then
    command_args+=(--prepare-only)
  fi

  local vendor_python_bin
  vendor_python_bin="$(cd -- "$(dirname -- "$vendor_python")" && pwd -P)"

  export CUDA_VISIBLE_DEVICES="$gpu"
  df -h /root
  git submodule update --init vendor/posterllava
  export PATH="$vendor_python_bin:$PATH"
  "${command_args[@]}"
}

main "$@"
