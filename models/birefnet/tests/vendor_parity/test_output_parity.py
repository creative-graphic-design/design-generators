"""Run the all-checkpoint parity comparison when Colab assets are staged."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_vendor_parity.py"


@pytest.mark.vendor_parity
def test_all_checkpoint_outputs_match_reference() -> None:
    """Compare every converted checkpoint with its pinned source implementation."""
    required = (
        "BIREFNET_VENDOR_REPO",
        "BIREFNET_CONVERTED_ROOT",
        "BIREFNET_INPUTS_DIR",
        "BIREFNET_PARITY_OUTPUT",
    )
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        pytest.fail(f"Set Colab parity paths before this run: {', '.join(missing)}")

    inputs = Path(os.environ["BIREFNET_INPUTS_DIR"])
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--vendor-repo",
            os.environ["BIREFNET_VENDOR_REPO"],
            "--converted-root",
            os.environ["BIREFNET_CONVERTED_ROOT"],
            "--images",
            str(inputs / "foreground.png"),
            str(inputs / "fine-boundary.png"),
            str(inputs / "cluttered.png"),
            "--output",
            os.environ["BIREFNET_PARITY_OUTPUT"],
        ],
        check=True,
        capture_output=True,
        text=True,
    )
