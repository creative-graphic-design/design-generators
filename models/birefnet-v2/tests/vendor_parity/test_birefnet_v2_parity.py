"""Compare the converted checkpoint with the pinned source implementation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.vendor_parity


def test_dis5k_outputs_match_reference(tmp_path: Path) -> None:
    """Require the three fixed images to pass source and package comparisons."""
    asset_paths = {
        "BIREFNET_V2_CHECKPOINT_NAME": os.environ.get("BIREFNET_V2_CHECKPOINT_NAME"),
        "BIREFNET_V2_VENDOR_ROOT": os.environ.get("BIREFNET_V2_VENDOR_ROOT"),
        "BIREFNET_V2_CHECKPOINT": os.environ.get("BIREFNET_V2_CHECKPOINT"),
        "BIREFNET_V2_CONVERTED": os.environ.get("BIREFNET_V2_CONVERTED"),
        "BIREFNET_V2_INPUTS": os.environ.get("BIREFNET_V2_INPUTS"),
    }
    missing = [name for name, value in asset_paths.items() if not value]
    for name in ("BIREFNET_V2_VENDOR_ROOT", "BIREFNET_V2_CONVERTED"):
        value = asset_paths[name]
        if value and not Path(value).is_dir():
            missing.append(name)

    checkpoint = asset_paths["BIREFNET_V2_CHECKPOINT"]
    if checkpoint and not Path(checkpoint).is_file():
        missing.append("BIREFNET_V2_CHECKPOINT")

    input_directory = asset_paths["BIREFNET_V2_INPUTS"]
    if input_directory:
        inputs_path = Path(input_directory)
        if not inputs_path.is_dir():
            missing.append("BIREFNET_V2_INPUTS")
        else:
            missing.extend(
                str(inputs_path / filename)
                for filename in ("subject.png", "fine-edges.png", "clutter.png")
                if not (inputs_path / filename).is_file()
            )

    if missing:
        message = f"Set BiRefNet-V2 parity asset paths before acceptance: {missing}"
        if os.environ.get("PARITY_REQUIRE") == "1":
            pytest.fail(message)
        pytest.skip(message)

    repository_root = Path(__file__).resolve().parents[4]
    inputs = Path(str(asset_paths["BIREFNET_V2_INPUTS"]))
    result_path = Path(
        os.environ.get("BIREFNET_V2_PARITY_OUTPUT", str(tmp_path / "parity.json"))
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            str(
                repository_root
                / "models"
                / "birefnet-v2"
                / "scripts"
                / "run_vendor_parity.py"
            ),
            "--vendor",
            str(asset_paths["BIREFNET_V2_VENDOR_ROOT"]),
            "--checkpoint",
            str(asset_paths["BIREFNET_V2_CHECKPOINT"]),
            "--checkpoint-name",
            str(asset_paths["BIREFNET_V2_CHECKPOINT_NAME"]),
            "--converted",
            str(asset_paths["BIREFNET_V2_CONVERTED"]),
            "--inputs",
            str(inputs / "subject.png"),
            str(inputs / "fine-edges.png"),
            str(inputs / "clutter.png"),
            "--device",
            "cpu",
            "--output",
            str(result_path),
        ],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    )

    report = json.loads(result_path.read_text(encoding="utf-8"))
    cases = report["cases"]
    assert report["source_revision"] == "48156c6d3e6966f61755604aa681a423e2e68d49"
    assert report["checkpoint_name"] == asset_paths["BIREFNET_V2_CHECKPOINT_NAME"]
    assert {case["input"] for case in cases} == {
        "subject.png",
        "fine-edges.png",
        "clutter.png",
    }
    assert all(case["preprocess_exact"] for case in cases)
    assert all(case["passed"] for case in cases)
    assert report["passed"] is True
