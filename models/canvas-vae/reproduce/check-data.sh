#!/usr/bin/env bash

# @file models/canvas-vae/reproduce/check-data.sh
# @brief Prepare RICO data or verify the Crello data path.
# @description
#   RICO is the default workflow. Crello checks need a CPU machine with enough
#   RAM for the archive and prepared records, plus its frozen encoder state.

set -Eeuo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."

# @description Prepare RICO by default or run the existing Crello data checks.
# @arg $1 encoder_state_path Path to the frozen untrained encoder state for Crello.
# @arg $2 encoder_state_sha256 SHA-256 digest of the encoder state for Crello.
# @option --workflow Select rico (default) or crello-data.
# @option --help Show usage without preparing data.
# @example
#   bash models/canvas-vae/reproduce/check-data.sh
#   bash models/canvas-vae/reproduce/check-data.sh --workflow crello-data "$ENCODER_STATE_PATH" "$ENCODER_STATE_SHA256"
main() {
  if [[ "${1:-}" == --help && $# -eq 1 ]]; then
    printf 'usage: bash models/canvas-vae/reproduce/check-data.sh [--workflow rico|crello-data] [ENCODER_STATE_PATH ENCODER_STATE_SHA256]\n'
    return 0
  fi
  local workflow=rico
  if [[ "${1:-}" == --workflow && $# -ge 2 ]]; then
    workflow="$2"
    shift 2
  fi
  case "$workflow" in
    rico)
      (($# == 0)) || { printf 'RICO accepts no extra arguments.\n' >&2; return 2; }
      uv run --package canvas-vae models/canvas-vae/scripts/prepare_rico.py
      ;;
    crello-data)
      [[ $# -eq 2 && -n "$1" && -n "$2" ]] || { printf 'Crello requires encoder state path and SHA-256.\n' >&2; return 2; }
      CUDA_VISIBLE_DEVICES="" bash models/canvas-vae/scripts/check_crello_data.sh "$1" "$2"
      ;;
    *)
      printf 'Workflow must be rico or crello-data.\n' >&2
      return 2
      ;;
  esac
}

main "$@"
