#!/usr/bin/env bash

# @file models/canvas-vae/reproduce/run-parity-checks.sh
# @brief Run RICO or Crello model agreement checks.
# @description
#   RICO is the default vendor environment; Crello uses the CPU convert and
#   training environment with prepared private splits and fixture files.

set -Eeuo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."

# @description Run the selected package parity workflow.
# @arg $1 fixture_hub_location URL of the private Crello fixture tree.
# @arg $2 fixture_array_sha256 SHA-256 digest of posterior_means.npy.
# @arg $3 fixture_manifest_sha256 SHA-256 digest of manifest.json.
# @option --workflow Select rico (default) or crello-model.
# @option --help Show usage without running parity checks.
# @example
#   bash models/canvas-vae/reproduce/run-parity-checks.sh
#   bash models/canvas-vae/reproduce/run-parity-checks.sh --workflow crello-model "$CRELLO_FIXTURE_HUB_LOCATION" "$CRELLO_FIXTURE_ARRAY_SHA256" "$CRELLO_FIXTURE_MANIFEST_SHA256"
main() {
  if [[ "${1:-}" == --help && $# -eq 1 ]]; then
    printf 'usage: bash models/canvas-vae/reproduce/run-parity-checks.sh [--workflow rico]\n'
    printf '       bash models/canvas-vae/reproduce/run-parity-checks.sh --workflow crello-model FIXTURE_HUB_LOCATION FIXTURE_ARRAY_SHA256 FIXTURE_MANIFEST_SHA256\n'
    return 0
  fi
  local workflow=rico
  if [[ "${1:-}" == --workflow && $# -ge 2 ]]; then
    workflow="$2"
    shift 2
  elif (($# != 0)); then
    printf 'Use --workflow with rico or crello-model.\n' >&2
    return 2
  fi
  case "$workflow" in
    rico)
      [[ $# -eq 0 ]] || { printf 'RICO does not accept fixture arguments.\n' >&2; return 2; }
      PARITY_REQUIRE=1 CUDA_VISIBLE_DEVICES="" uv run --package canvas-vae --extra training --extra vendor --with pytest pytest models/canvas-vae/tests/vendor_parity -m "vendor_parity and training" -rs
      ;;
    crello-model)
      [[ $# -eq 3 ]] || { printf 'Crello requires fixture tree URL, array SHA-256, and manifest SHA-256.\n' >&2; return 2; }
      [[ -n "$1" ]] || { printf 'Crello requires a fixture tree URL.\n' >&2; return 2; }
      [[ -n "$2" ]] || { printf 'Crello requires a fixture array SHA-256.\n' >&2; return 2; }
      [[ -n "$3" ]] || { printf 'Crello requires a fixture manifest SHA-256.\n' >&2; return 2; }
      CUDA_VISIBLE_DEVICES="" uv run --package canvas-vae --extra convert models/canvas-vae/scripts/compare_crello_training.py s0 --data-dir .cache/canvas-vae/crello/original-run-1/document --report-dir .cache/canvas-vae/reference/crello-model
      CUDA_VISIBLE_DEVICES="" uv run --package canvas-vae --extra convert models/canvas-vae/scripts/compare_crello_training.py run --data-dir .cache/canvas-vae/crello/package-run-1 --fixture-hub-location "$1" --fixture-array-sha256 "$2" --fixture-manifest-sha256 "$3" --report-dir .cache/canvas-vae/reference/crello-model
      PARITY_REQUIRE=1 CUDA_VISIBLE_DEVICES="" uv run --package canvas-vae --extra training --extra convert --with pytest pytest models/canvas-vae/tests/vendor_parity/test_canvas_vae_crello_training_parity.py -m "vendor_parity and training" -k crello_s0_s3 -rs
      ;;
    *)
      printf 'Workflow must be rico or crello-model.\n' >&2
      return 2
      ;;
  esac
}

main "$@"
