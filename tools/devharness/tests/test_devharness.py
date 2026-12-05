from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from devharness import baselines, git as git_checks, markdown


def test_read_entry_baseline_preserves_entries_and_ignores_empty_comments(
    tmp_path: Path,
) -> None:
    path = tmp_path / "baseline.txt"
    path.write_text("\n# comment\n entry \nvalue\n", encoding="utf-8")

    assert baselines.read_entry_baseline(path) == {" entry ", "value"}


def test_read_entry_baseline_requires_a_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        baselines.read_entry_baseline(tmp_path / "missing.txt")


def test_write_entry_baseline_preserves_one_line_header(tmp_path: Path) -> None:
    path = tmp_path / "baseline.txt"
    path.write_bytes(b"# Header\nz\n")

    baselines.write_entry_baseline(path, {"z", "a"})

    assert path.read_bytes() == b"# Header\na\nz\n"


def test_write_entry_baseline_preserves_multiline_header_bytes(tmp_path: Path) -> None:
    path = tmp_path / "baseline.txt"
    path.write_bytes(b"# First\r\n# Second\nz\n")

    baselines.write_entry_baseline(path, {"a"})

    assert path.read_bytes() == b"# First\r\n# Second\na\n"


def test_write_entry_baseline_terminates_unterminated_header_before_entries(
    tmp_path: Path,
) -> None:
    path = tmp_path / "baseline.txt"
    path.write_bytes(b"# H")

    baselines.write_entry_baseline(path, {"a"})

    assert path.read_bytes() == b"# H\na\n"


@pytest.mark.parametrize("header", [b"# Header\n", b"# Header"])
def test_write_entry_baseline_preserves_header_only_final_newline(
    tmp_path: Path, header: bytes
) -> None:
    path = tmp_path / "baseline.txt"
    path.write_bytes(header)

    baselines.write_entry_baseline(path, [])

    assert path.read_bytes() == header


def test_write_entry_baseline_writes_headerless_entries_sorted_with_newline(
    tmp_path: Path,
) -> None:
    path = tmp_path / "baseline.txt"

    baselines.write_entry_baseline(path, {"z", "a"})

    assert path.read_bytes() == b"a\nz\n"


def test_write_entry_baseline_writes_headerless_empty_as_empty_bytes(
    tmp_path: Path,
) -> None:
    path = tmp_path / "baseline.txt"

    baselines.write_entry_baseline(path, [])

    assert path.read_bytes() == b""


def test_write_entry_baseline_drops_comments_after_entry_data(tmp_path: Path) -> None:
    path = tmp_path / "baseline.txt"
    path.write_bytes(b"entry\n# trailing comment\n")

    baselines.write_entry_baseline(path, baselines.read_entry_baseline(path))

    assert path.read_bytes() == b"entry\n"


def test_diff_entry_baseline_returns_sorted_unexpected_and_stale_entries() -> None:
    current = {"unexpected-two", "unexpected-one", "shared"}
    baseline = {"stale-two", "stale-one", "shared"}

    assert baselines.diff_entry_baseline(current, baseline) == (
        ["unexpected-one", "unexpected-two"],
        ["stale-one", "stale-two"],
    )


def test_print_entries_writes_exact_diagnostics(
    capsys: pytest.CaptureFixture[str],
) -> None:
    baselines.print_entries("Header", "+", ["one", "two"])

    assert capsys.readouterr().err == "Header\n  + one\n  + two\n"

    baselines.print_entries("Ignored", "+", [])
    assert capsys.readouterr().err == ""


def test_git_output_returns_stdout_and_hides_failed_stderr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[str], Path]] = []

    def fake_run(
        command: list[str],
        *,
        check: bool,
        cwd: Path,
        stdout: int,
        stderr: int,
        text: bool,
    ) -> subprocess.CompletedProcess[str]:
        calls.append((command, cwd))
        assert check is False
        assert stdout == subprocess.PIPE
        assert stderr == subprocess.DEVNULL
        assert text is True
        return subprocess.CompletedProcess(
            command, 0, stdout="exact\n", stderr="hidden"
        )

    monkeypatch.setattr(git_checks.subprocess, "run", fake_run)

    assert git_checks.git_output(tmp_path, ["git", "status"]) == "exact\n"
    assert calls == [(["git", "status"], tmp_path)]


def test_git_output_returns_none_for_nonzero_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_run(
        command: list[str],
        *,
        check: bool,
        cwd: Path,
        stdout: int,
        stderr: int,
        text: bool,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="hidden")

    monkeypatch.setattr(git_checks.subprocess, "run", fake_run)

    assert git_checks.git_output(tmp_path, ["git", "status"]) is None


def test_markdown_primitives_preserve_tables_fences_and_heading_order() -> None:
    assert markdown.split_markdown_row(r"| a\|b | c |") == ["a|b", "c"]
    assert markdown.is_table_delimiter("| :--- | ---: |")

    text = """\
## First
one
```markdown
## Hidden
| hidden |
~~~
still hidden
```
### Second
two
~~~
# Hidden too
```
still hidden too
~~~
## Third
three
"""

    assert list(markdown.iter_unfenced_lines(text)) == [
        "## First",
        "one",
        "### Second",
        "two",
        "## Third",
        "three",
    ]
    assert markdown.split_markdown_row("| trailing\\") == ["trailing\\"]
    assert [
        (level, heading)
        for level, heading, _ in markdown.iter_heading_sections_with_level(text)
    ] == [
        (2, "First"),
        (3, "Second"),
        (2, "Third"),
    ]
    assert list(markdown.iter_heading_sections(text)) == [
        ("First", ["one"]),
        ("Second", ["two"]),
        ("Third", ["three"]),
    ]


def test_split_markdown_row_keeps_an_empty_leading_cell() -> None:
    assert markdown.split_markdown_row("||A|B") == ["", "A", "B"]


def test_unclosed_fence_hides_every_later_heading_and_fence() -> None:
    text = "## Visible\n````text\n## Hidden\n```\n~~~\n## Still hidden\n"

    assert list(markdown.iter_unfenced_lines(text)) == ["## Visible"]
    assert [
        (level, heading)
        for level, heading, _ in markdown.iter_heading_sections_with_level(text)
    ] == [(2, "Visible")]
    assert list(markdown.iter_fenced_blocks(text)) == [
        ("text", ["## Hidden", "```", "~~~", "## Still hidden"])
    ]


def test_markdown_heading_sections_use_commonmark_token_content() -> None:
    text = "## Heading ###  \nfirst\n\nSetext heading\n---\nsecond\n"

    assert list(markdown.iter_heading_sections_with_level(text)) == [
        (2, "Heading", ["first", ""]),
        (2, "Setext heading", ["second"]),
    ]


def test_markdown_line_fence_flags_follow_token_boundaries() -> None:
    text = "```text\nbody\n```\noutside"

    assert list(markdown.iter_markdown_lines(text)) == [
        markdown.MarkdownLine("```text", True, fence_opening=True, fence_info="text"),
        markdown.MarkdownLine("body", True),
        markdown.MarkdownLine("```", True, fence_closing=True),
        markdown.MarkdownLine("outside", False),
    ]


def test_longer_fence_closer_ends_code_block() -> None:
    text = "```text\ninside\n````\noutside\n"

    assert list(markdown.iter_unfenced_lines(text)) == ["outside"]
    assert list(markdown.iter_fenced_blocks(text)) == [("text", ["inside"])]


def test_backtick_fence_does_not_close_tilde_fence() -> None:
    text = "~~~text\ninside\n```\nstill inside\n~~~\noutside\n"

    assert list(markdown.iter_unfenced_lines(text)) == ["outside"]
    assert list(markdown.iter_fenced_blocks(text)) == [
        ("text", ["inside", "```", "still inside"])
    ]


def test_shorter_fence_closer_does_not_end_code_block() -> None:
    text = "````text\ninside\n```\nstill inside\n`````\noutside\n"

    assert list(markdown.iter_unfenced_lines(text)) == ["outside"]
    assert list(markdown.iter_fenced_blocks(text)) == [
        ("text", ["inside", "```", "still inside"])
    ]


def test_fence_info_trims_only_spaces_and_tabs() -> None:
    text = "```\u00a0text\u00a0\nbody\n```\n"

    assert list(markdown.iter_fenced_blocks(text)) == [("\u00a0text\u00a0", ["body"])]


def test_unicode_line_separator_does_not_end_a_markdown_line() -> None:
    text = "```text\nbody\u2028```\n## Hidden\n"

    assert list(markdown.iter_unfenced_lines(text)) == []
    assert list(markdown.iter_fenced_blocks(text)) == [
        ("text", ["body\u2028```", "## Hidden"])
    ]


@pytest.mark.parametrize("line_ending", ["\n", "\r", "\r\n"])
def test_fence_scanner_recognizes_commonmark_line_endings(line_ending: str) -> None:
    text = f"```text{line_ending}body{line_ending}```{line_ending}outside"

    assert list(markdown.iter_unfenced_lines(text)) == ["outside"]
    assert list(markdown.iter_fenced_blocks(text)) == [("text", ["body"])]


def test_three_space_fence_opener_hides_headings_inside() -> None:
    text = "## Before\n   ```text\n## Hidden\n   ```\n## After\n"

    assert [heading for heading, _ in markdown.iter_heading_sections(text)] == [
        "Before",
        "After",
    ]


def test_four_space_fence_opener_leaves_headings_visible() -> None:
    text = "## Before\n    ```text\n## Visible\n"

    assert [heading for heading, _ in markdown.iter_heading_sections(text)] == [
        "Before",
        "Visible",
    ]


def test_three_space_fence_closer_reveals_following_heading() -> None:
    text = "```text\n## Hidden\n   ```\n## Visible\n"

    assert [heading for heading, _ in markdown.iter_heading_sections(text)] == [
        "Visible",
    ]


def test_four_space_fence_closer_keeps_following_heading_hidden() -> None:
    text = "```text\n## Hidden\n    ```\n## Still hidden\n"

    assert list(markdown.iter_heading_sections(text)) == []
