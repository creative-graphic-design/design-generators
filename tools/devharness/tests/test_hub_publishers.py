"""Tests for shared Hub publisher discovery and badge policy."""

from __future__ import annotations

import pytest
from devharness.hub_publishers import (
    HUB_BADGE_COLORS,
    HUB_BADGE_STATUS_PAIRS,
    assert_hub_badge_matches_publisher,
)


def test_hub_badge_status_pairs_are_explicit() -> None:
    assert HUB_BADGE_STATUS_PAIRS == (
        ("planned-code-only", "published-code-only"),
        ("planned-weights", "published-weights"),
    )
    assert HUB_BADGE_COLORS == {
        "planned-code-only": "orange",
        "published-code-only": "brightgreen",
        "planned-weights": "orange",
        "published-weights": "brightgreen",
    }


@pytest.mark.parametrize(
    ("package", "message", "publishers"),
    [
        ("collage-diffusion", "published-code-only", {"collage-diffusion"}),
        ("another-model", "planned-code-only", set()),
    ],
)
def test_hub_badge_status_matches_publisher_presence(
    package: str, message: str, publishers: set[str]
) -> None:
    assert_hub_badge_matches_publisher(
        package, [message], {publisher: False for publisher in publishers}
    )


def test_weight_publishers_use_weight_badge_status() -> None:
    assert_hub_badge_matches_publisher(
        "weight-model", ["published-weights"], {"weight-model": True}
    )


@pytest.mark.parametrize(
    ("package", "message", "publishers", "diagnostic"),
    [
        (
            "collage-diffusion",
            "planned-code-only",
            {"collage-diffusion"},
            "must be 'published-code-only'",
        ),
        (
            "another-model",
            "published-code-only",
            set(),
            r"requires \[tool.design-generators.hub-publisher\] in pyproject.toml",
        ),
    ],
)
def test_hub_badge_status_rejects_publisher_mismatches(
    package: str,
    message: str,
    publishers: set[str],
    diagnostic: str,
) -> None:
    with pytest.raises(AssertionError, match=diagnostic):
        assert_hub_badge_matches_publisher(
            package, [message], {publisher: False for publisher in publishers}
        )
