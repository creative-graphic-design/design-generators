"""Reader-facing prose checks for model READMEs."""

from __future__ import annotations

import re
from pathlib import Path

from .constants import (
    MODEL_README_DEV_NOTE_BANNED_PATTERNS,
    MODEL_README_DIRECT_USE_BANNED_PATTERNS,
    MODEL_README_STAGE_CODE_PATTERNS,
)

_WRAPPER_FIRST_OPENING_RE = re.compile(
    r"^This\s+package\s+"
    r"(?:ports|loads|exposes|contains|wraps|implements|applies|is)\b",
    re.IGNORECASE,
)


def _frontmatter_and_body(text: str) -> tuple[str, str]:
    """Split optional YAML frontmatter from Markdown body."""
    if text.startswith("---\n"):
        end = text.find("\n---\n", 4)
        if end != -1:
            return text[4:end], text[end + 5 :]

    return "", text


def _strip_fenced_code(text: str) -> str:
    """Remove fenced code blocks so lint checks inspect prose only."""
    return re.sub(r"```.*?```", "", text, flags=re.DOTALL)


def _section(body: str, heading: str) -> str:
    """Return the body of a ``## <heading>`` section."""
    match = re.search(rf"^##\s+{re.escape(heading)}\s*$", body, flags=re.MULTILINE)
    if not match:
        return ""

    rest = body[match.end() :]
    next_heading = re.search(r"^##\s+", rest, flags=re.MULTILINE)
    return rest[: next_heading.start()] if next_heading else rest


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


def assert_reader_facing_opening(path: Path, text: str) -> None:
    """Ensure the opening summary of a model README uses a model-centric subject."""
    _, body = _frontmatter_and_body(text)
    h1_match = re.search(r"^#\s+.+$", body, flags=re.MULTILINE)
    if not h1_match:
        return

    rest = body[h1_match.end() :]
    next_h2 = re.search(r"^##\s+", rest, flags=re.MULTILINE)
    intro = rest[: next_h2.start()] if next_h2 else rest
    for line in intro.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("![", "[![", "<!--")):
            continue

        if _WRAPPER_FIRST_OPENING_RE.match(stripped):
            raise AssertionError(
                f"{path}: first prose line must use a model-centric subject "
                f"instead of wrapper phrasing, got {stripped!r}"
            )

        break


def assert_reader_facing_model_readme(path: Path, text: str) -> None:
    """Ensure a model README stays reader-facing."""
    assert_reader_facing_opening(path, text)

    frontmatter, body = _frontmatter_and_body(text)
    unfenced_body = _strip_fenced_code(body)

    for pattern in MODEL_README_STAGE_CODE_PATTERNS:
        if re.search(pattern, frontmatter):
            raise AssertionError(
                f"{path}: YAML frontmatter contains internal stage code "
                f"({pattern}); move stage tracking to TRAINING.md"
            )

        if re.search(pattern, unfenced_body):
            raise AssertionError(
                f"{path}: prose contains internal stage code ({pattern}); "
                "move stage tracking to TRAINING.md"
            )

    uses_body = _section(body, "Uses")
    direct_use = _strip_fenced_code(_subsection(uses_body, "Direct Use"))
    for pattern in MODEL_README_DIRECT_USE_BANNED_PATTERNS:
        if re.search(pattern, direct_use, flags=re.IGNORECASE):
            raise AssertionError(
                f"{path}: ### Direct Use contains maintainer/verification "
                f"wording ({pattern}); describe user tasks instead"
            )

    for pattern in MODEL_README_DEV_NOTE_BANNED_PATTERNS:
        if re.search(pattern, unfenced_body, flags=re.IGNORECASE):
            raise AssertionError(
                f"{path}: prose contains development/investigation note "
                f"({pattern}); move to REPRODUCING.md or TRAINING.md"
            )
