"""Reader-facing Markdown reference checker tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
CHECK_READER_REFERENCES = REPO_ROOT / "scripts" / "check_reader_facing_references.py"
GENERATED_START = "<!-- training-stage-evidence:generated:start -->"
GENERATED_END = "<!-- training-stage-evidence:generated:end -->"
LONG_ROW = f"| S0 | The sample run {'repeats its invented setup ' * 8}once. |"


def load_checker() -> ModuleType:
    """Load the checker script as a module."""
    spec = importlib.util.spec_from_file_location(
        "check_reader_facing_references", CHECK_READER_REFERENCES
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_doc(root: Path, relative_path: str, text: str) -> Path:
    """Write a reader-facing document under a temporary repository root."""
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_rejects_unlinked_references_in_headings_and_body(tmp_path: Path) -> None:
    checker = load_checker()
    path = write_doc(
        tmp_path,
        "docs/example.md",
        "# Results for issue #12\n\nThe pull request #34 changed the protocol.\n",
    )

    violations = checker.current_violations(tmp_path)

    assert [
        (item.path, item.line, item.location, item.reference) for item in violations
    ] == [
        (path, 1, "heading", "#12"),
        (path, 3, "body", "#34"),
    ]
    assert checker.check_reader_facing_references(tmp_path) == 1


def test_accepts_contextual_markdown_links_and_autolinks(tmp_path: Path) -> None:
    checker = load_checker()
    write_doc(
        tmp_path,
        "docs/example.md",
        "See [issue #12](https://github.com/creative-graphic-design/design-generators/issues/148).\n"
        "See <https://github.com/creative-graphic-design/design-generators/issues/148#issue-148>.\n"
        "See [issue #56][issue-ref].\n\n"
        "See [issue #78].\n\n"
        "[issue-ref]: /issues/56\n"
        "[issue #78]: /issues/78\n",
    )

    assert checker.current_violations(tmp_path) == []
    assert checker.check_reader_facing_references(tmp_path) == 0


def test_rejects_hashes_in_prose_and_ignores_tables_fences_and_urls(
    tmp_path: Path,
) -> None:
    checker = load_checker()
    sha256 = "a" * 64
    commit = "b" * 40
    path = write_doc(
        tmp_path,
        "docs/example.md",
        f"The output is `{sha256}`; [record]({sha256}.json).\n"
        f"[{sha256}](record.json) names the checked file.\n"
        f"[{sha256}][record-ref]\n[record-ref]: https://example.test/{sha256}.json\n"
        "\n"
        "| file | SHA-256 |\n"
        "| --- | --- |\n"
        f"| archive.zip | {sha256} |\n"
        "\n"
        "```text\n"
        f"{sha256}\n"
        "```\n"
        f"URL https://example.test/{sha256}\n"
        f"Source commit `{commit}`.\n"
        f"Pinned source [commit](https://example.test/commit/{commit}).\n"
        "| revision | result |\n| --- | --- |\n"
        f"| {commit} | passed |\n"
        f"[{commit}]: https://example.test/{commit}.html\n",
    )

    violations = checker.hash_violations_for_document(path)

    assert [(item.line, item.value) for item in violations] == [
        (1, sha256),
        (2, sha256),
        (3, sha256),
        (14, commit),
        (19, commit),
    ]


def test_changed_sentence_lengths_use_codepoints_and_parse_markdown(
    tmp_path: Path,
) -> None:
    checker = load_checker()
    path = tmp_path / "docs" / "example.md"
    text = f"""{"A" * 199}.
{"界" * 200}.
| item | value |
| --- | --- |
| {"D" * 200}. | ignored |
| {"E" * 100} e.g. Apple {"F" * 100}. | {"G" * 100} i.e. The {"H" * 100}. |
| .cache/{"P" * 220}.json; .cache/{"Q" * 220}.json | artifact paths |
```text
{"C" * 250}
```
Long prose can use etc. and e.g. the vs. other i.e. a {"x" * 147}.
{"A" * 100}. Bar {"B" * 100}. {"A" * 100}. Éclair{"B" * 100}.
{"語" * 120}。{"字" * 120}！ See https://example.com. {"D" * 199}.
Foo. <https://x> and {"E" * 191}. Bar. `code` and {"F" * 191}.
"""

    violations = checker.sentence_length_violations_for_document(
        path, text, {1, 2, 3, 5, 6, 7, 9, 11, 12, 13, 14}
    )

    assert [(item.line, item.length) for item in violations] == list(
        zip((2, 5, 6, 6, 11), (201, 201, 213, 211, 202))
    )


def test_long_sentence_does_not_split_at_supported_abbreviations(
    tmp_path: Path,
) -> None:
    checker = load_checker()
    path = tmp_path / "docs" / "example.md"
    sentence = (
        "A" * 20
        + " etc. Apple e.g. Apple vs. Other i.e. The cf. System approx. The "
        + "B" * 125
        + "."
    )
    text = sentence + "\n"

    violations = checker.sentence_length_violations_for_document(path, text, {1})

    assert len(sentence) > 200
    assert [(item.line, item.length) for item in violations] == [(1, len(sentence))]


def test_changed_sentence_length_keeps_escaped_table_pipes_in_cell(
    tmp_path: Path,
) -> None:
    checker = load_checker()
    path = tmp_path / "docs" / "example.md"
    sentence = "A" * 108 + r"\|" + "B" * 109 + "."
    text = "| item | value |\n| --- | --- |\n| " + sentence + " | short |\n"

    violations = checker.sentence_length_violations_for_document(path, text, {3})

    assert len(sentence) == 220
    assert [(item.line, item.length) for item in violations] == [(3, 220)]


def test_added_markdown_lines_tracks_new_side_line_numbers() -> None:
    checker = load_checker()
    diff = (
        "diff --git a/docs/example.md b/docs/example.md\n"
        "--- a/docs/example.md\n"
        "+++ b/docs/example.md\n"
        "@@ -4,2 +4,3 @@\n"
        " old line\n"
        "-removed line\n"
        "+added line\n"
        "+second added line\n"
    )

    assert checker.added_markdown_lines(diff) == {"docs/example.md": {5, 6}}


def test_changed_sentence_length_checks_added_lines_starting_with_double_plus(
    tmp_path: Path,
) -> None:
    checker = load_checker()
    path = tmp_path / "docs" / "example.md"
    sentence = "++" + "A" * 201 + "."
    diff = (
        "diff --git a/docs/example.md b/docs/example.md\n"
        "--- a/docs/example.md\n"
        "+++ b/docs/example.md\n"
        "@@ -0,0 +1 @@\n"
        "+" + sentence + "\n"
    )

    changed_lines = checker.added_markdown_lines(diff)["docs/example.md"]
    violations = checker.sentence_length_violations_for_document(
        path, sentence + "\n", changed_lines
    )

    assert changed_lines == {1}
    assert [(item.line, item.length) for item in violations] == [(1, len(sentence))]


def test_changed_sentence_length_uses_merge_base_for_diverged_branches(
    tmp_path: Path,
) -> None:
    checker = load_checker()
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", *args],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    git("init", "-b", "main")
    git("config", "user.name", "test")
    git("config", "user.email", "test@example.com")
    write_doc(repo, "models/ralf/TRAINING.md", "Shared starting sentence.\n")
    git("add", "models/ralf/TRAINING.md")
    git("commit", "-m", "initial training document")

    inherited_sentence = (
        "The newer main sentence includes "
        + "a repeated comparison context " * 8
        + "for the regression test."
    )
    write_doc(repo, "models/ralf/TRAINING.md", inherited_sentence + "\n")
    git("commit", "-am", "add long sentence on main")
    git("switch", "-c", "feature")
    write_doc(repo, "docs/feature.md", "The PR adds this short sentence.\n")
    git("add", "docs/feature.md")
    git("commit", "-m", "add unrelated feature documentation")
    head = git("rev-parse", "HEAD")

    git("switch", "main")
    write_doc(repo, "models/ralf/TRAINING.md", "The current main sentence is short.\n")
    git("commit", "-am", "shorten the sentence on main")
    base = git("rev-parse", "HEAD")

    two_dot_diff = subprocess.run(
        ["git", "diff", "--unified=0", base, head, "--", "*.md"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    two_dot_changed_lines = checker.added_markdown_lines(two_dot_diff)
    assert two_dot_changed_lines["models/ralf/TRAINING.md"] == {1}
    assert checker.sentence_length_violations_for_document(
        repo / "models" / "ralf" / "TRAINING.md",
        git("show", f"{head}:models/ralf/TRAINING.md") + "\n",
        {1},
    )

    assert checker.changed_sentence_length_violations(repo, base, head) == []


def test_changed_sentence_length_uses_current_base_after_rebase(
    tmp_path: Path,
) -> None:
    checker = load_checker()
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", *args],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    git("init", "-b", "main")
    git("config", "user.name", "test")
    git("config", "user.email", "test@example.com")
    write_doc(repo, "models/ralf/TRAINING.md", "Shared starting sentence.\n")
    git("add", "models/ralf/TRAINING.md")
    git("commit", "-m", "initial training document")
    recorded_base = git("rev-parse", "HEAD")

    git("switch", "-c", "feature")
    write_doc(repo, "docs/feature.md", "The PR adds this short sentence.\n")
    git("add", "docs/feature.md")
    git("commit", "-m", "add feature documentation")

    git("switch", "main")
    inherited_sentence = (
        "The current main sentence includes "
        + "a repeated comparison context " * 8
        + "that the PR does not change."
    )
    write_doc(repo, "models/ralf/TRAINING.md", inherited_sentence + "\n")
    git("commit", "-am", "add long sentence on main")
    current_base = git("rev-parse", "HEAD")

    git("switch", "feature")
    git("rebase", "main")
    head = git("rev-parse", "HEAD")

    stale_base_diff = subprocess.run(
        ["git", "diff", "--unified=0", f"{recorded_base}...{head}", "--", "*.md"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    stale_base_changed_lines = checker.added_markdown_lines(stale_base_diff)
    assert stale_base_changed_lines["models/ralf/TRAINING.md"] == {1}
    assert checker.sentence_length_violations_for_document(
        repo / "models" / "ralf" / "TRAINING.md",
        git("show", f"{head}:models/ralf/TRAINING.md") + "\n",
        {1},
    )

    assert (
        checker.changed_sentence_length_violations(
            repo, recorded_base, head, current_base
        )
        == []
    )


@pytest.mark.parametrize(
    ("moved_lines", "expected_lines"),
    [
        ([GENERATED_START, LONG_ROW, GENERATED_END], []),
        ([GENERATED_START, GENERATED_END, LONG_ROW], [11]),
        ([GENERATED_START, LONG_ROW], [10]),
        ([GENERATED_START, LONG_ROW, GENERATED_START, GENERATED_END], [10]),
    ],
    ids=["inside", "outside", "unclosed", "restarted"],
)
def test_changed_sentence_length_ignores_only_closed_generated_regions(
    tmp_path: Path, moved_lines: list[str], expected_lines: list[int]
) -> None:
    checker = load_checker()
    relative_path = "models/example/TRAINING.md"
    notes = [f"Invented note {index}." for index in range(8)]

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True
        ).stdout

    git("init", "-b", "main")
    git("config", "user.name", "test")
    git("config", "user.email", "test@example.com")
    write_doc(tmp_path, relative_path, "\n".join([*moved_lines, *notes]) + "\n")
    git("add", relative_path)
    git("commit", "-m", "add training document")

    write_doc(tmp_path, relative_path, "\n".join([*notes, *moved_lines]) + "\n")
    git("add", relative_path)
    added = checker.added_markdown_lines(git("diff", "--cached", "--unified=0"))
    assert added == {relative_path: set(range(9, 9 + len(moved_lines)))}

    violations = checker.changed_sentence_length_violations(tmp_path)

    assert [item.line for item in violations] == expected_lines


def test_generated_region_markers_match_the_evidence_checker() -> None:
    checker = load_checker()
    evidence_checker = (
        REPO_ROOT / "scripts" / "check_training_stage_evidence.py"
    ).read_text(encoding="utf-8")

    assert f'GENERATED_START = "{checker.GENERATED_START}"' in evidence_checker
    assert f'GENERATED_END = "{checker.GENERATED_END}"' in evidence_checker


def test_current_check_covers_package_readmes_and_reproduction_guides(
    tmp_path: Path,
) -> None:
    checker = load_checker()
    sha256 = "c" * 64
    write_doc(tmp_path, "models/example/README.md", f"Digest `{sha256}`.\n")
    write_doc(
        tmp_path,
        "models/example/REPRODUCING.md",
        f"See [record](record-{sha256}.json).\n",
    )

    violations = checker.current_violations(tmp_path)

    assert [
        (item.path.relative_to(tmp_path).as_posix(), item.line, item.value)
        for item in violations
        if hasattr(item, "value")
    ] == [("models/example/README.md", 1, sha256)]


def test_rejects_escaped_and_undefined_reference_links(tmp_path: Path) -> None:
    checker = load_checker()
    write_doc(
        tmp_path,
        "docs/example.md",
        r"\[issue #12](#issue-12)" + "\n[issue #34][missing]\n",
    )

    violations = checker.current_violations(tmp_path)

    assert [(item.line, item.reference) for item in violations] == [
        (1, "#12"),
        (2, "#34"),
    ]


def test_checks_inline_code_but_ignores_fenced_examples(tmp_path: Path) -> None:
    checker = load_checker()
    path = write_doc(
        tmp_path,
        "models/example/TRAINING.md",
        "Use `#12` or \\#13 only as a linked reference.\n\n"
        "```text\n#34 is an example value.\n```\n",
    )

    violations = checker.current_violations(tmp_path)

    assert len(violations) == 2
    assert violations[0].path == path
    assert violations[0].line == 1
    assert violations[0].location == "body"
    assert violations[0].reference == "#12"
    assert violations[1].reference == "#13"


def test_rejects_exact_english_and_japanese_empty_markers(tmp_path: Path) -> None:
    checker = load_checker()
    path = write_doc(
        tmp_path,
        "docs/example.md",
        "This document describes.\n\n"
        "In this section we will\n\n"
        "本ドキュメントでは。\n\n"
        "In conclusion.\n\n"
        "結論として\n\n"
        "This document describes the protocol.\n\n"
        "In conclusion, the protocol passes.\n",
    )

    violations = checker.slop_violations_for_document(path)

    assert [(item.line, item.category, item.marker) for item in violations] == [
        (1, "empty introduction marker", "This document describes"),
        (3, "empty introduction marker", "In this section we will"),
        (5, "empty introduction marker", "本ドキュメントでは"),
        (7, "empty conclusion marker", "In conclusion"),
        (9, "empty conclusion marker", "結論として"),
    ]


def test_rejects_duplicate_headings_but_allows_unique_headings(tmp_path: Path) -> None:
    checker = load_checker()
    path = write_doc(
        tmp_path,
        "docs/example.md",
        "# Guide\n\n## Results\n\n### Results ##\n\n## Other\n",
    )

    violations = checker.slop_violations_for_document(path)

    assert len(violations) == 1
    assert violations[0].path == path
    assert violations[0].line == 5
    assert violations[0].category == "duplicate heading"
    assert violations[0].marker == "Results"
    assert violations[0].detail == "first occurrence at line 3"


def test_ignores_slop_looking_text_in_fenced_examples(tmp_path: Path) -> None:
    checker = load_checker()
    path = write_doc(
        tmp_path,
        "docs/example.md",
        "```text\nThis document describes\n\n## Results\n\nIn conclusion\n```\n",
    )

    assert checker.slop_violations_for_document(path) == []


def test_model_cards_reject_unfinished_markers_and_vendor_paths(
    tmp_path: Path,
) -> None:
    checker = load_checker()
    card_path = write_doc(
        tmp_path,
        "models/example/README.md",
        "# Model Card for Example\n\n"
        "Switch dataset later (TODO).\n"
        "Metrics are TBD and FIXME.\n"
        "See `vendor/example/model.py`.\n\n"
        "See [the source](vendor/example/model.py).\n"
        "Ignore https://example.org/vendor/documentation and https://example.org/TODO.\n\n"
        "```text\n"
        "TODO in fenced example\n"
        "vendor/example/ignored.py\n"
        "```\n",
    )
    write_doc(
        tmp_path,
        "models/example/REPRODUCING.md",
        "Check out `vendor/example/model.py` locally.\n",
    )
    write_doc(
        tmp_path,
        "docs/data-sources.md",
        "Record a TODO when a dataset mirror is pending.\n",
    )

    violations = checker.current_violations(tmp_path)

    assert [
        (item.path, item.line, item.category, item.marker) for item in violations
    ] == [
        (card_path, 3, "unfinished marker", "TODO"),
        (card_path, 4, "unfinished marker", "TBD"),
        (card_path, 4, "unfinished marker", "FIXME"),
        (card_path, 5, "monorepo-internal vendor path", "vendor/"),
        (card_path, 7, "monorepo-internal vendor path", "vendor/"),
    ]


def test_current_reader_facing_documents_pass() -> None:
    checker = load_checker()

    assert checker.check_reader_facing_references(REPO_ROOT) == 0
