"""Shared Markdown parsing primitives for training-document checkers."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from io import StringIO

from markdown_it import MarkdownIt
from markdown_it.token import Token


@dataclass(frozen=True)
class MarkdownLine:
    """One source line with its fenced-code-block state."""

    text: str
    in_fence: bool
    fence_opening: bool = False
    fence_closing: bool = False
    fence_info: str = ""


def split_markdown_row(line: str) -> list[str]:
    """Extract a Markdown table row's cells from parser tokens."""
    for cell_count in range(1, line.count("|") + 2):
        delimiter = "|" + "|".join("---" for _ in range(cell_count)) + "|"
        rows = _table_rows(f"{line}\n{delimiter}\n")
        if rows:
            return rows[0]

    return [line.strip()]


def is_table_delimiter(line: str) -> bool:
    """Return whether markdown-it-py recognizes a Markdown table delimiter."""
    for cell_count in range(1, line.count("|") + 2):
        header = "|" + "|".join("header" for _ in range(cell_count)) + "|"
        if _table_rows(f"{header}\n{line}\n"):
            return True

    return False


def _iter_markdown_source_lines(text: str) -> Iterable[str]:
    for line in StringIO(text, newline=None):
        yield line.removesuffix("\n")


def _markdown_parser(*, enable_tables: bool = False) -> MarkdownIt:
    parser = MarkdownIt("commonmark")
    if enable_tables:
        parser.enable("table")

    return parser


def _table_rows(text: str) -> list[list[str]]:
    """Return cell content from table row tokens in a Markdown table."""
    rows: list[list[str]] = []
    current_row: list[str] | None = None
    in_table = False

    for token in _markdown_parser(enable_tables=True).parse(text):
        if token.type == "table_open":
            in_table = True
        elif token.type == "table_close":
            in_table = False
        elif in_table and token.type == "tr_open":
            current_row = []
        elif in_table and token.type == "inline" and current_row is not None:
            current_row.append(token.content)
        elif in_table and token.type == "tr_close" and current_row is not None:
            rows.append(current_row)
            current_row = None

    return rows


def _fenced_token_details(
    token: Token, source_lines: list[str]
) -> tuple[int, int, bool]:
    """Return a fence token's line range and whether its range includes a closer."""
    if token.map is None:
        raise ValueError("fenced block token is missing its source map")

    start, end = token.map
    content_lines = token.content.count("\n") + int(
        bool(token.content) and not token.content.endswith("\n")
    )
    includes_closer = end - start == content_lines + 2
    return start, min(end, len(source_lines)), includes_closer


def iter_markdown_lines(text: str) -> Iterable[MarkdownLine]:
    """Yield source lines with fenced blocks located by CommonMark tokens."""
    source_lines = list(_iter_markdown_source_lines(text))
    line_states = [MarkdownLine(line, False) for line in source_lines]

    for token in _markdown_parser().parse(text):
        if token.type != "fence":
            continue

        start, end, includes_closer = _fenced_token_details(token, source_lines)
        if start >= end:
            continue

        line_states[start] = MarkdownLine(
            source_lines[start],
            True,
            fence_opening=True,
            fence_info=token.info,
        )
        closing_line = end - 1 if includes_closer else None
        for line_number in range(start + 1, end):
            is_closing_line = line_number == closing_line
            line_states[line_number] = MarkdownLine(
                source_lines[line_number],
                True,
                fence_closing=is_closing_line,
            )

    yield from line_states


def iter_fenced_blocks(text: str) -> Iterable[tuple[str, list[str]]]:
    """Yield fenced code-block info strings and source body lines."""
    source_lines = list(_iter_markdown_source_lines(text))
    for token in _markdown_parser().parse(text):
        if token.type != "fence":
            continue

        start, end, includes_closer = _fenced_token_details(token, source_lines)
        body_end = end - int(includes_closer)
        yield token.info, source_lines[start + 1 : body_end]


def iter_unfenced_lines(text: str) -> Iterable[str]:
    """Yield Markdown source lines outside tokenized fenced code blocks."""
    source_lines = list(_iter_markdown_source_lines(text))
    fenced_line_numbers: set[int] = set()
    for token in _markdown_parser().parse(text):
        if token.type == "fence":
            start, end, _ = _fenced_token_details(token, source_lines)
            fenced_line_numbers.update(range(start, end))

    yield from (
        line
        for line_number, line in enumerate(source_lines)
        if line_number not in fenced_line_numbers
    )


def iter_heading_sections_with_level(
    text: str,
) -> Iterable[tuple[int, str, list[str]]]:
    """Yield heading level, inline content, and non-fenced section lines."""
    source_lines = list(_iter_markdown_source_lines(text))
    tokens = _markdown_parser().parse(text)
    fenced_line_numbers: set[int] = set()
    headings: list[tuple[int, int, int, str]] = []

    for token_index, token in enumerate(tokens):
        if token.type == "fence":
            start, end, _ = _fenced_token_details(token, source_lines)
            fenced_line_numbers.update(range(start, end))
            continue

        if token.type != "heading_open" or token.map is None:
            continue

        inline = tokens[token_index + 1]
        if inline.type != "inline":
            raise ValueError("heading token is missing inline content")

        headings.append(
            (int(token.tag[1:]), token.map[0], token.map[1], inline.content)
        )

    for heading_index, (level, _, body_start, heading) in enumerate(headings):
        body_end = (
            headings[heading_index + 1][1]
            if heading_index + 1 < len(headings)
            else len(source_lines)
        )
        body_lines = [
            source_lines[line_number]
            for line_number in range(body_start, body_end)
            if line_number not in fenced_line_numbers
        ]
        yield level, heading, body_lines


def iter_heading_sections(text: str) -> Iterable[tuple[str, list[str]]]:
    """Yield Markdown heading text with the lines inside that heading."""
    for _, current_heading, current_lines in iter_heading_sections_with_level(text):
        yield current_heading, current_lines
