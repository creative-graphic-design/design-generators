"""Run and validate CPU source/package vendor parity."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import TypedDict, cast

import pytest

pytestmark = pytest.mark.vendor_parity


class _MaskResult(TypedDict):
    passed: bool


class _PreprocessingResult(TypedDict):
    exact: bool
    passed: bool


class _CaseResult(TypedDict):
    name: str
    same_tensor: _MaskResult
    preprocessing: _PreprocessingResult
    end_to_end: _MaskResult
    passed: bool


class _ParityResult(TypedDict):
    cases: list[_CaseResult]
    same_tensor: _MaskResult
    preprocessing: _PreprocessingResult
    end_to_end: _MaskResult
    passed: bool


def test_three_vendor_parity_comparisons_pass(tmp_path: Path) -> None:
    """Run source and package inference and require every comparison to pass."""
    asset_paths = {
        "MVANET_PARITY_CHECKPOINT": os.environ.get("MVANET_PARITY_CHECKPOINT"),
        "MVANET_PARITY_VENDOR_ROOT": os.environ.get("MVANET_PARITY_VENDOR_ROOT"),
        "MVANET_PARITY_MODEL_PATH": os.environ.get("MVANET_PARITY_MODEL_PATH"),
        "MVANET_PARITY_NATURAL_IMAGE": os.environ.get("MVANET_PARITY_NATURAL_IMAGE"),
    }
    missing = [name for name, value in asset_paths.items() if value is None]
    if missing:
        message = f"Set parity input paths before running acceptance: {missing}"
        if os.environ.get("PARITY_REQUIRE") == "1":
            pytest.fail(message)
        pytest.skip(message)

    repository_root = Path(__file__).resolve().parents[4]
    result_path = Path(
        os.environ.get("MVANET_PARITY_RESULT", str(tmp_path / "parity.json"))
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            str(
                repository_root
                / "models"
                / "mvanet"
                / "scripts"
                / "run_vendor_parity.py"
            ),
            "--checkpoint",
            cast(str, asset_paths["MVANET_PARITY_CHECKPOINT"]),
            "--vendor-root",
            cast(str, asset_paths["MVANET_PARITY_VENDOR_ROOT"]),
            "--model-path",
            cast(str, asset_paths["MVANET_PARITY_MODEL_PATH"]),
            "--natural-image",
            cast(str, asset_paths["MVANET_PARITY_NATURAL_IMAGE"]),
            "--output",
            str(result_path),
        ],
        cwd=repository_root,
        check=True,
    )

    result = cast(_ParityResult, json.loads(result_path.read_text(encoding="utf-8")))
    assert {case["name"] for case in result["cases"]} == {
        "synthetic_square_1024",
        "synthetic_nonsquare_517x381",
        "natural_forest_original",
    }
    assert all(case["same_tensor"]["passed"] for case in result["cases"])
    assert all(case["preprocessing"]["exact"] for case in result["cases"])
    assert all(case["end_to_end"]["passed"] for case in result["cases"])
    assert result["same_tensor"]["passed"] is True
    assert result["preprocessing"]["passed"] is True
    assert result["end_to_end"]["passed"] is True
    assert result["passed"] is True
