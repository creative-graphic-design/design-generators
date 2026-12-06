#!/usr/bin/env bash

# @file models/layoutganpp/reproduce/run-parity-checks.sh
# @brief Run the LayoutGAN++ vendor-parity tests.
# @description Compare package outputs against the recorded vendor fixtures.

set -Eeuo pipefail

uv run --package layoutganpp pytest models/layoutganpp/tests/vendor_parity -m vendor_parity -q
