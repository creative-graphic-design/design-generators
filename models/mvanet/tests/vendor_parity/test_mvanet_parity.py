"""Acceptance checks for saved CPU vendor-parity results."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import cast

import pytest

pytestmark = pytest.mark.vendor_parity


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

    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert cast(dict[str, object], result["same_tensor"])["passed"] is True
    assert cast(dict[str, object], result["preprocessing"])["passed"] is True
    assert cast(dict[str, object], result["end_to_end"])["passed"] is True
    assert result["passed"] is True
