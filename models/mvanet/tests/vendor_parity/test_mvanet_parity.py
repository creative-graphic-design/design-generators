"""Acceptance checks for saved CPU vendor-parity results."""

from __future__ import annotations

import json
import os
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


def test_three_vendor_parity_comparisons_pass() -> None:
    """Require every requested model, preprocessing, and end-to-end comparison."""
    result_path = Path(
        os.environ.get("MVANET_PARITY_RESULT", ".cache/mvanet/parity.json")
    )
    if not result_path.is_file():
        message = (
            "Run models/mvanet/scripts/run_vendor_parity.py before parity acceptance"
        )
        if os.environ.get("PARITY_REQUIRE") == "1":
            pytest.fail(message)
        pytest.skip(message)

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
