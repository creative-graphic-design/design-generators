"""Shared Markdown parsing primitives for training-document checkers."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class MarkdownLine:
    """One source line with its fenced-code-block state."""

    text: str
    in_fence: bool
    fence_opening: bool = False
    fence_closing: bool = False
    fence_info: str = ""


def split_markdown_row(line: str) -> list[str]:
    """Split a simple Markdown table row into stripped cells."""
    cells: list[str] = []
    current: list[str] = []
    escaped = False
    for char in line.strip().strip("|"):
        if escaped:
            current.append(char)
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == "|":
            cells.append("".join(current).strip())
            current = []
        else:
            current.append(char)

    if escaped:
        current.append("\\")

    cells.append("".join(current).strip())
    return cells


def is_table_delimiter(line: str) -> bool:
    """Return whether a Markdown table row is a delimiter row."""
    cells = split_markdown_row(line)
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells)


def _iter_markdown_source_lines(text: str) -> Iterable[str]:
    line_start = 0
    for ending in re.finditer(r"\r\n|\r|\n", text):
        yield text[line_start : ending.start()]
        line_start = ending.end()

    if line_start < len(text):
        yield text[line_start:]


def iter_markdown_lines(text: str) -> Iterable[MarkdownLine]:
    """Yield Markdown lines with fenced blocks recognized by their delimiters."""
    fence_marker: str | None = None
    fence_length = 0

    for line in _iter_markdown_source_lines(text):
        if fence_marker is None:
            opening = _fence_opener(line)
            if opening is None:
                yield MarkdownLine(line, False)
                continue

            fence_marker, fence_length, info = opening
            yield MarkdownLine(line, True, fence_opening=True, fence_info=info)
            continue

        closing = _is_fence_closer(line, fence_marker, fence_length)
        yield MarkdownLine(line, True, fence_closing=closing)
        if closing:
            fence_marker = None
            fence_length = 0


def iter_fenced_blocks(text: str) -> Iterable[tuple[str, list[str]]]:
    """Yield fenced code-block info strings and body lines, including unclosed blocks."""
    info: str | None = None
    body: list[str] = []

    for line in iter_markdown_lines(text):
        if line.fence_opening:
            info = line.fence_info
            body = []
        elif info is not None and line.fence_closing:
            yield info, body
            info = None
            body = []
        elif info is not None:
            body.append(line.text)

    if info is not None:
        yield info, body


def iter_unfenced_lines(text: str) -> Iterable[str]:
    """Yield Markdown lines outside fenced code blocks."""
    for line in iter_markdown_lines(text):
        if not line.in_fence:
            yield line.text


def iter_heading_sections_with_level(
    text: str,
) -> Iterable[tuple[int, str, list[str]]]:
    """Yield Markdown heading level, text, and section lines outside fences."""
    current_heading: str | None = None
    current_level: int | None = None
    current_lines: list[str] = []

    for line in iter_unfenced_lines(text):
        match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if match:
            if current_heading is not None:
                assert current_level is not None
                yield current_level, current_heading, current_lines
                current_lines = []

            current_level = len(match.group(1))
            current_heading = match.group(2).strip()
            continue

        if current_heading is not None:
            current_lines.append(line)

    if current_heading is not None:
        assert current_level is not None
        yield current_level, current_heading, current_lines


def _fence_opener(line: str) -> tuple[str, int, str] | None:
    indentation = len(line) - len(line.lstrip(" "))
    if indentation > 3:
        return None

    candidate = line[indentation:]
    if not candidate or candidate[0] not in "`~":
        return None

    marker = candidate[0]
    length = len(candidate) - len(candidate.lstrip(marker))
    if length < 3:
        return None

    info = candidate[length:]
    if marker == "`" and "`" in info:
        return None

    return marker, length, info.strip(" \t")


def _is_fence_closer(line: str, marker: str, minimum_length: int) -> bool:
    indentation = len(line) - len(line.lstrip(" "))
    if indentation > 3:
        return False

    candidate = line[indentation:]
    length = len(candidate) - len(candidate.lstrip(marker))
    return length >= minimum_length and not candidate[length:].strip(" \t")


def iter_heading_sections(text: str) -> Iterable[tuple[str, list[str]]]:
    """Yield Markdown heading text with the lines inside that heading."""
    for _, current_heading, current_lines in iter_heading_sections_with_level(text):
        yield current_heading, current_lines
