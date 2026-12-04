#!/usr/bin/env bash

# @file models/canvas-vae/scripts/check_crello_data.sh
# @brief Run the fixed Crello reference and package data checks.
# @description
#   Run from the repository root. Source data and generated records remain in
#   the private cache paths passed to the individual checks.
# @arg $1 encoder_state_path Path to the frozen untrained encoder state.
# @arg $2 encoder_state_sha256 SHA-256 digest of the encoder state.
# @example
#   bash models/canvas-vae/scripts/check_crello_data.sh "$ENCODER_STATE_PATH" "$ENCODER_STATE_SHA256"
set -euo pipefail

encoder_state_path="${1:?pass the encoder state path}"
encoder_state_sha256="${2:?pass the encoder state SHA-256}"

if [[ ! -f "$encoder_state_path" ]]; then
    printf 'Encoder state not found: %s\n' "$encoder_state_path" >&2
    exit 2
fi

if [[ ! "$encoder_state_sha256" =~ ^[[:xdigit:]]{64}$ ]]; then
    printf 'Encoder state SHA-256 must contain 64 hexadecimal characters.\n' >&2
    exit 2
fi

uv sync --package canvas-vae --extra convert
uv run --package canvas-vae --extra convert models/canvas-vae/scripts/download_crello.py --archive .cache/canvas-vae/crello/crello-dataset-v1.zip --extract-to .cache/canvas-vae/crello/source
uv run --package canvas-vae --extra convert models/canvas-vae/scripts/prepare_crello.py --source-dir .cache/canvas-vae/crello/source --output-dir .cache/canvas-vae/crello/package-run-1
uv run --package canvas-vae --extra convert models/canvas-vae/scripts/prepare_crello.py --source-dir .cache/canvas-vae/crello/source --output-dir .cache/canvas-vae/crello/package-run-2
uv run --package canvas-vae --extra convert models/canvas-vae/scripts/compare_crello_cache_runs.py --first-run .cache/canvas-vae/crello/package-run-1 --second-run .cache/canvas-vae/crello/package-run-2
uv run --package canvas-vae --extra convert models/canvas-vae/scripts/run_crello_reference.py --vendor-root vendor/canvas-vae --source-dir .cache/canvas-vae/crello/source --encoder-path "$encoder_state_path" --output-dir .cache/canvas-vae/crello/reference
uv run --package canvas-vae --extra convert models/canvas-vae/scripts/compare_crello_beam_runs.py --first-run .cache/canvas-vae/crello/reference/run-1 --second-run .cache/canvas-vae/crello/reference/run-2
uv run --package canvas-vae --extra convert models/canvas-vae/scripts/write_crello_fixture.py --reference-run .cache/canvas-vae/crello/reference/run-1 --package-dir .cache/canvas-vae/crello/package-run-1 --fixture-dir .cache/canvas-vae/crello/fixture --encoder-path "$encoder_state_path" --encoder-state-sha256 "$encoder_state_sha256"
uv run --package canvas-vae --extra convert models/canvas-vae/scripts/compare_crello_s4.py --vendor-root vendor/canvas-vae --reference-run .cache/canvas-vae/crello/reference/run-1 --package-dir .cache/canvas-vae/crello/package-run-1 --fixture-dir .cache/canvas-vae/crello/fixture
