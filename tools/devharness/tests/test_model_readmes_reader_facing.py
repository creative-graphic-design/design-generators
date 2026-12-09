"""Tests for reader-facing model README contract checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from devharness.checks.model_readmes.reader_facing import (
    assert_reader_facing_model_readme,
    assert_reader_facing_opening,
)

_CLEAN_README = """---
language:
  - en
license: "apache-2.0"
tags:
  - "demo"
---

# Model Card for LaMa

<!-- comment before badges -->
![badge](https://img.shields.io/static/v1?label=test&message=ok)

LaMa fills masked regions of RGB images using fast Fourier convolutions.

## Model Details

### Model Description

LaMa reconstructs missing structures across large masks.

```text
S0-S5 inside a fenced code block is ignored.
```

## Uses

### Direct Use

Use LaMa to remove unwanted objects or artifacts from RGB images.
"""


def test_reader_facing_opening_accepts_model_subject() -> None:
    assert_reader_facing_opening(Path("models/lama/README.md"), _CLEAN_README)


def test_reader_facing_handles_missing_frontmatter_and_sections() -> None:
    assert_reader_facing_model_readme(
        Path("models/lama/README.md"),
        "Plain prose without frontmatter or headings.\n",
    )


@pytest.mark.parametrize(
    "opening",
    [
        "This package ports LaMa into a transformers pipeline.",
        "This package loads the converted big-lama checkpoint.",
        "This package exposes LaMa as a pipeline.",
        "This package contains a LaMa processor.",
        "This package wraps LaMa in a pipeline.",
        "This package implements LaMa for inpainting.",
    ],
)
def test_reader_facing_opening_rejects_wrapper_subject(opening: str) -> None:
    text = _CLEAN_README.replace(
        "LaMa fills masked regions of RGB images using fast Fourier convolutions.",
        opening,
    )
    with pytest.raises(AssertionError, match="model-centric subject"):
        assert_reader_facing_opening(Path("models/lama/README.md"), text)


def test_reader_facing_model_readme_accepts_clean_readme() -> None:
    assert_reader_facing_model_readme(Path("models/lama/README.md"), _CLEAN_README)


@pytest.mark.parametrize(
    ("target", "replacement", "match"),
    [
        (
            '  - "demo"',
            '  - "s5-practical-reproduction"',
            "YAML frontmatter contains internal stage code",
        ),
        (
            "LaMa reconstructs missing structures across large masks.",
            "S0-S4 staged checks pass; S5 full-run reproduction is not claimed.",
            "prose contains internal stage code",
        ),
        (
            "Use LaMa to remove unwanted objects or artifacts from RGB images.",
            "Use this package for conversion checks and agreement checks.",
            "Direct Use contains maintainer/verification wording",
        ),
        (
            "Use LaMa to remove unwanted objects or artifacts from RGB images.",
            "Use this package for CPU smoke tests and parity preparation.",
            "Direct Use contains maintainer/verification wording",
        ),
        (
            "LaMa reconstructs missing structures across large masks.",
            "The first package scope covers basic inference only.",
            "development/investigation note",
        ),
        (
            "LaMa reconstructs missing structures across large masks.",
            "Weight redistribution is blocked until maintainers verify the license.",
            "development/investigation note",
        ),
        (
            "LaMa reconstructs missing structures across large masks.",
            "Ordinary tests use synthetic images.",
            "development/investigation note",
        ),
        (
            "LaMa reconstructs missing structures across large masks.",
            "The upstream repository returns HTTP 404.",
            "development/investigation note",
        ),
    ],
)
def test_reader_facing_model_readme_rejects_violations(
    target: str, replacement: str, match: str
) -> None:
    text = _CLEAN_README.replace(target, replacement)
    with pytest.raises(AssertionError, match=match):
        assert_reader_facing_model_readme(Path("models/lama/README.md"), text)
