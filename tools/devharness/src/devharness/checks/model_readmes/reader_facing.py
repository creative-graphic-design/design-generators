"""Reader-facing prose checks for model READMEs."""

from __future__ import annotations

import re
from pathlib import Path

from .constants import (
    MODEL_README_DEV_NOTE_BANNED_PATTERNS,
    MODEL_README_DIRECT_USE_BANNED_PATTERNS,
)
from .card import section, without_frontmatter_and_code


def _subsection(parent_text: str, heading: str) -> str:
    """Return the body of a ``### <heading>`` subsection inside ``parent_text``."""
    match = re.search(
        rf"^###\s+{re.escape(heading)}\s*$",
        parent_text,
        flags=re.MULTILINE,
    )
    if not match:
        return ""

    rest = parent_text[match.end() :]
    next_heading = re.search(r"^#{2,3}\s+", rest, flags=re.MULTILINE)
    return rest[: next_heading.start()] if next_heading else rest


def assert_reader_facing_model_readme(path: Path, text: str) -> None:
    """Ensure a model README stays reader-facing."""
    body = without_frontmatter_and_code(text)

    uses_body = section(body, "## Uses")
    direct_use = _subsection(uses_body, "Direct Use")
    for pattern in MODEL_README_DIRECT_USE_BANNED_PATTERNS:
        if re.search(pattern, direct_use, flags=re.IGNORECASE):
            raise AssertionError(
                f"{path}: ### Direct Use contains maintainer/verification "
                f"wording ({pattern}); describe user tasks instead"
            )

    for pattern in MODEL_README_DEV_NOTE_BANNED_PATTERNS:
        if re.search(pattern, body, flags=re.IGNORECASE):
            raise AssertionError(
                f"{path}: prose contains development/investigation note "
                f"({pattern}); move to REPRODUCING.md or TRAINING.md"
            )
