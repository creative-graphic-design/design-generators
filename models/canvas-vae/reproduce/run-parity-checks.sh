#!/usr/bin/env bash

# @file models/canvas-vae/reproduce/run-parity-checks.sh
# @brief Run RICO or Crello model agreement checks.
# @description
#   RICO is the default vendor environment; Crello uses the CPU convert and
#   training environment with prepared private splits and fixture files.

set -Eeuo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."

# @description Run the selected package parity workflow.
# @noargs
# @option --workflow Select rico (default) or crello-model.
# @option --help Show usage without running parity checks.
# @example
#   bash models/canvas-vae/reproduce/run-parity-checks.sh
#   bash models/canvas-vae/reproduce/run-parity-checks.sh --workflow crello-model
main() {
  if [[ "${1:-}" == --help && $# -eq 1 ]]; then
    printf 'usage: bash models/canvas-vae/reproduce/run-parity-checks.sh [--workflow rico|crello-model]\n'
    return 0
  fi
  local workflow=rico
  if [[ "${1:-}" == --workflow && $# -eq 2 ]]; then
    workflow="$2"
  elif (($# != 0)); then
    printf 'Use --workflow with rico or crello-model.\n' >&2
    return 2
  fi
  case "$workflow" in
    rico)
      PARITY_REQUIRE=1 CUDA_VISIBLE_DEVICES="" uv run --locked --package canvas-vae --extra training --extra vendor --with pytest pytest models/canvas-vae/tests/vendor_parity -m "vendor_parity and training" -rs
      ;;
    crello-model)
      : "${CRELLO_FIXTURE_HUB_LOCATION:?Set CRELLO_FIXTURE_HUB_LOCATION to the fixture tree URL.}"
      : "${CRELLO_FIXTURE_ARRAY_SHA256:?Set CRELLO_FIXTURE_ARRAY_SHA256 to the fixture array digest.}"
      : "${CRELLO_FIXTURE_MANIFEST_SHA256:?Set CRELLO_FIXTURE_MANIFEST_SHA256 to the fixture manifest digest.}"
      CUDA_VISIBLE_DEVICES="" uv run --locked --package canvas-vae --extra convert models/canvas-vae/scripts/compare_crello_training.py s0 --data-dir .cache/canvas-vae/crello/original-run-1/document --report-dir .cache/canvas-vae/reference/crello-model
      CUDA_VISIBLE_DEVICES="" uv run --locked --package canvas-vae --extra convert models/canvas-vae/scripts/compare_crello_training.py run --data-dir .cache/canvas-vae/crello/package-run-1 --fixture-hub-location "$CRELLO_FIXTURE_HUB_LOCATION" --fixture-array-sha256 "$CRELLO_FIXTURE_ARRAY_SHA256" --fixture-manifest-sha256 "$CRELLO_FIXTURE_MANIFEST_SHA256" --report-dir .cache/canvas-vae/reference/crello-model
      PARITY_REQUIRE=1 CUDA_VISIBLE_DEVICES="" uv run --locked --package canvas-vae --extra training --extra convert --with pytest pytest models/canvas-vae/tests/vendor_parity/test_canvas_vae_crello_training_parity.py -m "vendor_parity and training" -k crello_s0_s3 -rs
      ;;
    *)
      printf 'Workflow must be rico or crello-model.\n' >&2
      return 2
      ;;
  esac
}

main "$@"
