"""Reject unlinked issue and pull-request references in reader-facing docs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_RE = re.compile(r"(?<!\w)#\d+\b")
SHA256_RE = re.compile(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])", re.IGNORECASE)
COMMIT_SHA_RE = re.compile(r"(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])", re.IGNORECASE)
FENCE_RE = re.compile(r"^\s*(```|~~~)")
HEADING_RE = re.compile(r"^\s*#{1,6}\s+")
REFERENCE_DEFINITION_RE = re.compile(r"^\s{0,3}\[([^\]\n]+)\]:\s*(?:<[^>\n]+>|\S+)")
TABLE_DELIMITER_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
DIFF_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
SENTENCE_END_RE = re.compile(
    r"(?i)(?<!\b(?:e\.g|i\.e|etc)\.)(?<!\b(?:vs|cf)\.)(?<!\bapprox\.)(?<=[.!?])\s+|(?<=[。！？])"
)
# An unlisted abbreviation followed by a capitalized word can split a long sentence and let it pass.
# A sentence starting with a lowercase word joins the previous one and can make the check fail; reword it.
INLINE_CODE_RE = re.compile(r"`+[^`]*`+")
URL_RE = re.compile(r"(?:https?://|mailto:)\S*[^\s.!?]", re.IGNORECASE)
UNFINISHED_MARKER_RE = re.compile(r"\b(?:TODO|TBD|FIXME)\b")
VENDOR_PATH_RE = re.compile(r"(?<![A-Za-z0-9_.-])vendor/")
SENTENCE_LIMIT = 200
# Keep these equal to check_training_stage_evidence.py, whose third-party imports
# are unavailable where CI runs this script.
GENERATED_START = "<!-- training-stage-evidence:generated:start -->"
GENERATED_END = "<!-- training-stage-evidence:generated:end -->"
TRAILING_PUNCTUATION = ".!?;:,。！？；：、…"

# Include only exact standalone English intro fragments: a prefix match would
# flag useful prose such as "This document describes the stage protocol".
EMPTY_INTRO_MARKERS_EN = (
    "This document describes",
    "In this section we will",
)
# Keep the Japanese list separate so additions can be reviewed by language;
# the exact-standalone rule excludes informative Japanese sentences too.
EMPTY_INTRO_MARKERS_JA = ("本ドキュメントでは",)

# Keep conclusion markers exact and standalone: a sentence such as "In
# conclusion, the package passes S0" carries information and is excluded.
EMPTY_CONCLUSION_MARKERS_EN = ("In conclusion",)
EMPTY_CONCLUSION_MARKERS_JA = ("結論として", "まとめると")


@dataclass(frozen=True)
class ReferenceViolation:
    """An unlinked issue or pull-request reference in reader-facing prose."""

    path: Path
    line: int
    reference: str
    location: str

    def format(self, root: Path) -> str:
        """Return a stable human-readable violation line."""
        relative_path = self.path.relative_to(root).as_posix()
        return (
            f"{relative_path}:{self.line}: {self.location} contains "
            f"unlinked issue/PR reference {self.reference}"
        )


@dataclass(frozen=True)
class SlopViolation:
    """A deterministic, curated slop marker in reader-facing prose."""

    path: Path
    line: int
    category: str
    marker: str
    detail: str = ""

    def format(self, root: Path) -> str:
        """Return a stable human-readable violation line."""
        relative_path = self.path.relative_to(root).as_posix()
        suffix = f" ({self.detail})" if self.detail else ""
        return f"{relative_path}:{self.line}: {self.category}: {self.marker}{suffix}"


@dataclass(frozen=True)
class HashViolation:
    """A commit SHA or SHA-256 value in reader-facing Markdown prose."""

    path: Path
    line: int
    value: str

    def format(self, root: Path) -> str:
        """Return a stable human-readable violation line."""
        relative_path = self.path.relative_to(root).as_posix()
        return f"{relative_path}:{self.line}: hash value in prose: {self.value}"


@dataclass(frozen=True)
class SentenceLengthViolation:
    """A changed prose sentence longer than the repository limit."""

    path: Path
    line: int
    length: int

    def format(self, root: Path) -> str:
        """Return a stable human-readable violation line."""
        relative_path = self.path.relative_to(root).as_posix()
        return (
            f"{relative_path}:{self.line}: prose sentence has {self.length} "
            f"codepoints; limit is {SENTENCE_LIMIT}"
        )


def reader_facing_paths(root: Path = ROOT) -> list[Path]:
    """Return Markdown files covered by the reader-facing documentation rule."""
    paths = sorted((root / "docs").glob("*.md"))
    paths.extend(sorted((root / "models").glob("*/TRAINING.md")))
    return [path for path in paths if path.is_file()]


def model_card_paths(root: Path = ROOT) -> list[Path]:
    """Return published model-card README files."""
    return [
        path for path in sorted((root / "models").glob("*/README.md")) if path.is_file()
    ]


def hash_reader_facing_paths(root: Path = ROOT) -> list[Path]:
    """Return package and repository Markdown checked for prose hashes."""
    paths = [root / "README.md"]
    paths.extend(
        path
        for path in sorted((root / "docs").rglob("*.md"))
        if not {"api", "plans", "vendor", "generated"}.intersection(
            path.relative_to(root).parts
        )
    )
    paths.extend(sorted((root / "lib").glob("*/README.md")))
    for name in ("README.md", "TRAINING.md", "REPRODUCING.md"):
        paths.extend(sorted((root / "models").glob(f"*/{name}")))

    return [path for path in paths if path.is_file()]


def _closing_parenthesis(line: str, opening: int) -> int | None:
    """Return the closing parenthesis for a simple Markdown link target."""
    escaped = False
    for index in range(opening + 1, len(line)):
        character = line[index]
        if escaped:
            escaped = False
        elif character == "\\":
            escaped = True
        elif character == ")":
            return index
    return None


def _reference_key(value: str) -> str:
    """Normalize a Markdown reference label for definition matching."""
    return re.sub(r"\s+", " ", value.strip()).casefold()


def reference_definitions(text: str) -> set[str]:
    """Return defined Markdown reference-link labels outside code fences."""
    definitions: set[str] = set()

    in_fence = False
    fence_marker = ""

    for line in text.splitlines():
        fence_match = FENCE_RE.match(line)

        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif marker == fence_marker:
                in_fence = False
                fence_marker = ""
            continue
        if in_fence:
            continue

        if match := REFERENCE_DEFINITION_RE.match(line):
            definitions.add(_reference_key(match.group(1)))
    return definitions


def mask_markdown_links(
    line: str,
    definitions: set[str] | None = None,
    preserve_labels: bool = False,
) -> str:
    """Replace Markdown links with spaces, optionally preserving labels.

    Keeping line length unchanged preserves match positions for callers.
    """
    characters = list(line)
    index = 0
    while index < len(line):
        opening = index
        if line[index] == "!" and index + 1 < len(line) and line[index + 1] == "[":
            opening = index + 1

        if line[opening] == "[" and (opening == 0 or line[opening - 1] != "\\"):
            label_end = line.find("]", opening + 1)
            if label_end != -1:
                end = label_end + 1

                valid_link = False
                if end < len(line) and line[end] == "(":
                    target_end = _closing_parenthesis(line, end)
                    if target_end is not None:
                        end = target_end + 1
                        valid_link = True

                elif end < len(line) and line[end] == "[":
                    reference_end = line.find("]", end + 1)
                    reference_label = (
                        line[end + 1 : reference_end] or line[opening + 1 : label_end]
                        if reference_end != -1
                        else ""
                    )
                    if (
                        reference_end != -1
                        and definitions is not None
                        and _reference_key(reference_label) in definitions
                    ):
                        end = reference_end + 1
                        valid_link = True
                elif (
                    definitions is not None
                    and _reference_key(line[opening + 1 : label_end]) in definitions
                ):
                    valid_link = True
                if valid_link:
                    start = label_end + 1 if preserve_labels else index
                    characters[start:end] = [" "] * (end - start)
                    index = end
                    continue
        if line[index] == "<":
            autolink_end = line.find(">", index + 1)
            if autolink_end != -1 and re.match(
                r"(?:https?://|mailto:)", line[index + 1 : autolink_end]
            ):
                characters[index : autolink_end + 1] = [" "] * (
                    autolink_end + 1 - index
                )
                if preserve_labels:
                    characters[index] = "<"

                index = autolink_end + 1
                continue
        index += 1
    return "".join(characters)


def _heading_text(line: str) -> str | None:
    """Return heading text without an optional ATX closing marker."""
    match = HEADING_RE.match(line)
    if match is None:
        return None
    return re.sub(r"\s+#+\s*$", "", line[match.end() :].strip())


def _normalized_heading(line: str) -> str | None:
    """Return a case-insensitive heading key, or ``None`` for other lines."""
    heading = _heading_text(line)
    if heading is None:
        return None
    return re.sub(r"\s+", " ", heading).casefold()


def _empty_marker(paragraph: str) -> tuple[str, str] | None:
    """Return the category and marker for an exact empty marker paragraph."""
    normalized = re.sub(r"\s+", " ", paragraph).strip()
    marker = normalized.rstrip(TRAILING_PUNCTUATION).strip()
    english_marker = marker.casefold()

    for candidate in EMPTY_INTRO_MARKERS_EN:
        if english_marker == candidate.casefold():
            return "empty introduction marker", candidate

    for candidate in EMPTY_INTRO_MARKERS_JA:
        if marker == candidate:
            return "empty introduction marker", candidate

    for candidate in EMPTY_CONCLUSION_MARKERS_EN:
        if english_marker == candidate.casefold():
            return "empty conclusion marker", candidate

    for candidate in EMPTY_CONCLUSION_MARKERS_JA:
        if marker == candidate:
            return "empty conclusion marker", candidate

    return None


def _unfenced_lines(text: str) -> list[tuple[int, str | None]]:
    """Return lines outside fences, with ``None`` marking a fence boundary."""
    lines: list[tuple[int, str | None]] = []
    in_fence = False
    fence_marker = ""

    for line_number, line in enumerate(text.splitlines(), start=1):
        fence_match = FENCE_RE.match(line)

        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif marker == fence_marker:
                in_fence = False
                fence_marker = ""

            lines.append((line_number, None))
            continue

        if not in_fence:
            lines.append((line_number, line))
    return lines


def _markdown_table_lines(lines: list[tuple[int, str | None]]) -> set[int]:
    """Return line numbers belonging to Markdown tables."""
    table_lines: set[int] = set()
    for index in range(1, len(lines)):
        header_number, header = lines[index - 1]
        delimiter_number, delimiter = lines[index]
        if (
            header is None
            or delimiter is None
            or "|" not in header
            or not TABLE_DELIMITER_RE.match(delimiter)
        ):
            continue

        table_lines.update((header_number, delimiter_number))
        for row_number, row in lines[index + 1 :]:
            if row is None or "|" not in row:
                break

            table_lines.add(row_number)

    return table_lines


def hash_violations_for_document(path: Path) -> list[HashViolation]:
    """Return commit and SHA-256 values outside tables, fences, and link URLs."""
    text = path.read_text(encoding="utf-8")
    definitions = reference_definitions(text)
    lines = _unfenced_lines(text)
    table_lines = _markdown_table_lines(lines)
    violations: list[HashViolation] = []
    for line_number, line in lines:
        if line is None or line_number in table_lines:
            continue

        definition = REFERENCE_DEFINITION_RE.match(line)
        prose = (
            line[: definition.end(1) + 1]
            if definition
            else mask_markdown_links(line, definitions, preserve_labels=True)
        )
        prose = re.sub(
            r"(?:https?://|mailto:)\S+",
            lambda match: " " * len(match.group()),
            prose,
            flags=re.IGNORECASE,
        )
        for pattern in (SHA256_RE, COMMIT_SHA_RE):
            for match in pattern.finditer(prose):
                violations.append(HashViolation(path, line_number, match.group()))

    return violations


def added_markdown_lines(diff: str) -> dict[str, set[int]]:
    """Return added line numbers by new-side Markdown path from unified diff."""
    added: dict[str, set[int]] = {}
    path: str | None = None
    line_number: int | None = None
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            path = None
            line_number = None
            continue

        if line_number is None and line.startswith("+++ b/"):
            path = line[6:]
            continue

        if match := DIFF_HUNK_RE.match(line):
            line_number = int(match.group(1))
            continue

        if line.startswith("+"):
            if path is not None and path.endswith(".md") and line_number is not None:
                added.setdefault(path, set()).add(line_number)
                line_number += 1
        elif line.startswith(" ") and line_number is not None:
            line_number += 1

    return added


def split_unescaped_table_cells(line: str) -> list[str]:
    """Split a Markdown table row at pipes not escaped by an odd backslash."""
    cells: list[str] = []
    start = 0
    backslashes = 0
    for index, character in enumerate(line):
        if character == "\\":
            backslashes += 1
            continue

        if character == "|" and backslashes % 2 == 0:
            cells.append(line[start:index])
            start = index + 1

        backslashes = 0

    cells.append(line[start:])
    return cells


def _generated_evidence_lines(text: str) -> set[int]:
    """Return lines in closed generated regions, which authors cannot edit."""
    generated: set[int] = set()
    start: int | None = None
    for line_number, line in enumerate(text.splitlines(), start=1):
        if line.strip() == GENERATED_START:
            start = line_number
        elif line.strip() == GENERATED_END and start is not None:
            generated.update(range(start, line_number + 1))
            start = None

    return generated


def sentence_length_violations_for_document(
    path: Path, text: str, changed_lines: set[int]
) -> list[SentenceLengthViolation]:
    """Check changed prose, excluding code, links, and generated evidence rows."""
    changed_lines = changed_lines - _generated_evidence_lines(text)
    definitions = reference_definitions(text)
    lines = _unfenced_lines(text)
    table_lines = _markdown_table_lines(lines)
    violations: list[SentenceLengthViolation] = []
    for line_number, line in lines:
        if (
            line is None
            or line_number not in changed_lines
            or REFERENCE_DEFINITION_RE.match(line)
        ):
            continue

        table_line = line_number in table_lines
        if table_line and TABLE_DELIMITER_RE.match(line):
            continue

        prose = mask_markdown_links(line, definitions, preserve_labels=True)
        prose = INLINE_CODE_RE.sub(lambda _: "`", prose)
        prose = URL_RE.sub(" ", prose)
        cells = split_unescaped_table_cells(prose) if table_line else [prose]
        for cell in cells:
            references = [item.strip() for item in cell.split(";")]
            if (
                table_line
                and len(references) > 1
                and all(
                    "/" in item and not re.search(r"\s", item) for item in references
                )
            ):
                continue

            cell = re.sub(r"\s+", " ", cell)
            sentences: list[str] = []
            start = 0
            for boundary in SENTENCE_END_RE.finditer(cell):
                if cell[boundary.start() - 1] in ".!?" and not (
                    boundary.end() < len(cell)
                    and (
                        cell[boundary.end()].isupper()
                        or cell[boundary.end()].isdigit()
                        or cell[boundary.end()] in "\"'“‘«‹([{<`"
                    )
                ):
                    continue

                sentences.append(cell[start : boundary.start()])
                start = boundary.end()

            sentences.append(cell[start:])
            for sentence in sentences:
                length = len(sentence.strip())
                if length > SENTENCE_LIMIT:
                    violations.append(
                        SentenceLengthViolation(path, line_number, length)
                    )

    return violations


def changed_sentence_length_violations(
    root: Path = ROOT,
    base: str | None = None,
    head: str | None = None,
    current_base: str | None = None,
) -> list[SentenceLengthViolation]:
    """Check added prose sentences against the current base or staged index."""
    if (base is None) != (head is None):
        raise ValueError("base and head must be supplied together")

    if current_base is not None and base is None:
        raise ValueError("current_base requires base and head")

    command = [
        "git",
        "diff",
        "--no-ext-diff",
        "--no-color",
        "--unified=0",
        "--no-renames",
    ]
    if base is None:
        command.append("--cached")
    elif head is not None:
        command.append(f"{current_base or base}...{head}")

    command.extend(("--", "*.md"))
    diff = subprocess.run(
        command,
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout
    paths = {
        path.relative_to(root).as_posix(): path
        for path in hash_reader_facing_paths(root)
    }
    violations: list[SentenceLengthViolation] = []
    for relative_path, changed_lines in added_markdown_lines(diff).items():
        if relative_path not in paths:
            continue

        content = subprocess.run(
            ["git", "show", f"{head}:{relative_path}"]
            if head
            else ["git", "show", f":{relative_path}"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout
        path = paths[relative_path]
        violations.extend(
            sentence_length_violations_for_document(path, content, changed_lines)
        )

    return violations


def slop_violations_for_document(path: Path) -> list[SlopViolation]:
    """Return curated deterministic slop markers in one document."""
    text = path.read_text(encoding="utf-8")
    definitions = reference_definitions(text)
    lines = _unfenced_lines(text)
    violations: list[SlopViolation] = []
    headings: dict[str, int] = {}
    paragraph_lines: list[tuple[int, str]] = []

    def flush_paragraph() -> None:
        if not paragraph_lines:
            return
        paragraph = "\n".join(line for _, line in paragraph_lines)
        if marker := _empty_marker(mask_markdown_links(paragraph, definitions)):
            category, marker_text = marker
            violations.append(
                SlopViolation(path, paragraph_lines[0][0], category, marker_text)
            )
        paragraph_lines.clear()

    for line_number, line in lines:
        if line is None:
            flush_paragraph()
            continue
        heading_match = HEADING_RE.match(line)
        heading_text = _heading_text(line)
        heading = _normalized_heading(line)
        if heading is not None:
            assert heading_match is not None
            assert heading_text is not None
            flush_paragraph()
            if heading in headings:
                violations.append(
                    SlopViolation(
                        path,
                        line_number,
                        "duplicate heading",
                        heading_text,
                        f"first occurrence at line {headings[heading]}",
                    )
                )
            else:
                headings[heading] = line_number
            continue
        if line.strip():
            paragraph_lines.append((line_number, line))
        else:
            flush_paragraph()
    flush_paragraph()
    return violations


def violations_for_document(path: Path) -> list[ReferenceViolation]:
    """Return unlinked issue and pull-request references in one document."""
    text = path.read_text(encoding="utf-8")
    definitions = reference_definitions(text)
    violations: list[ReferenceViolation] = []
    in_fence = False
    fence_marker = ""

    for line_number, line in enumerate(text.splitlines(), start=1):
        fence_match = FENCE_RE.match(line)

        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True

                fence_marker = marker
            elif marker == fence_marker:
                in_fence = False
                fence_marker = ""
            continue

        if in_fence:
            continue

        if REFERENCE_DEFINITION_RE.match(line):
            continue

        location = "heading" if HEADING_RE.match(line) else "body"
        masked_line = mask_markdown_links(line, definitions)

        for match in REFERENCE_RE.finditer(masked_line):
            violations.append(
                ReferenceViolation(path, line_number, match.group(), location)
            )
    return violations


def model_card_violations_for_document(path: Path) -> list[SlopViolation]:
    """Return unfinished markers and monorepo-internal vendor paths in a model card."""
    text = path.read_text(encoding="utf-8")
    violations: list[SlopViolation] = []
    for line_number, line in _unfenced_lines(text):
        if line is None or REFERENCE_DEFINITION_RE.match(line):
            continue

        content = URL_RE.sub(lambda match: " " * len(match.group()), line)
        for match in UNFINISHED_MARKER_RE.finditer(content):
            violations.append(
                SlopViolation(path, line_number, "unfinished marker", match.group())
            )

        for match in VENDOR_PATH_RE.finditer(content):
            violations.append(
                SlopViolation(
                    path,
                    line_number,
                    "monorepo-internal vendor path",
                    match.group(),
                )
            )

    return violations


def current_violations(
    root: Path = ROOT,
) -> list[ReferenceViolation | SlopViolation | HashViolation]:
    """Return reference, slop, and hash violations under the root."""
    violations: list[ReferenceViolation | SlopViolation | HashViolation] = []
    for path in reader_facing_paths(root):
        violations.extend(violations_for_document(path))
        violations.extend(slop_violations_for_document(path))
    for path in hash_reader_facing_paths(root):
        violations.extend(hash_violations_for_document(path))

    for path in model_card_paths(root):
        violations.extend(model_card_violations_for_document(path))

    return violations


def check_reader_facing_references(root: Path = ROOT) -> int:
    """Check reader-facing docs for references, slop markers, and hashes."""
    violations = current_violations(root)
    if not violations:
        return 0
    print("Reader-facing documentation violations:", file=sys.stderr)
    for violation in violations:
        print(f"  {violation.format(root)}", file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    """Run the reader-facing reference checker."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--changed-sentence-length", action="store_true")
    parser.add_argument("--base")
    parser.add_argument("--current-base")
    parser.add_argument("--head")
    args = parser.parse_args(argv)
    if args.changed_sentence_length:
        if (args.base is None) != (args.head is None):
            parser.error("--base and --head must be supplied together")

        if args.current_base is not None and args.base is None:
            parser.error("--current-base requires --base and --head")

        violations = changed_sentence_length_violations(
            args.root, args.base, args.head, args.current_base
        )
        if not violations:
            return 0

        print("Changed prose sentence length violations:", file=sys.stderr)
        for violation in violations:
            print(f"  {violation.format(args.root)}", file=sys.stderr)

        return 1

    if args.base is not None or args.current_base is not None or args.head is not None:
        parser.error("--base and --head require --changed-sentence-length")

    return check_reader_facing_references(args.root)


if __name__ == "__main__":
    raise SystemExit(main())
