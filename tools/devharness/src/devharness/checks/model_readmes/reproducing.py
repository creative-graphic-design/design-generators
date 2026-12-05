"""Reproducibility links and command contracts."""

from __future__ import annotations

import re
import shlex
import subprocess
from pathlib import Path

from devharness.baselines import read_entry_baseline
from devharness.markdown import (
    iter_fenced_blocks,
    iter_markdown_lines,
    iter_unfenced_lines,
    split_markdown_row,
)

from .card import section
from .constants import CODE_ONLY_SLUGS, PROMPT_ONLY_SLUGS

STEP_TABLE_HEADER = (
    "Step",
    "Availability and required inputs",
    "Runtime and extras",
    "Resources and evidence",
    "Outputs",
)


def assert_readme_reproducibility_link(path: Path, text: str) -> None:
    """Require a short absolute link from a model README to REPRODUCING.md."""
    reproducibility_section = section(text, "## Reproducibility")
    absolute_link = (
        "https://github.com/creative-graphic-design/design-generators/blob/main/"
        f"models/{path.parent.name}/REPRODUCING.md"
    )
    if absolute_link not in reproducibility_section:
        raise AssertionError(
            f"{path}: Reproducibility must link REPRODUCING.md as {absolute_link}"
        )

    if (
        "uv run --package " in reproducibility_section
        or "```" in reproducibility_section
    ):
        raise AssertionError(
            f"{path}: README Reproducibility must be a short link, not a walkthrough"
        )


def assert_reproducing_commands(path: Path, text: str) -> None:
    """Require ordered, runnable reproduction commands in REPRODUCING.md."""
    if "uv run --package " not in text:
        raise AssertionError(f"{path}: REPRODUCING.md must contain uv package commands")

    lower = text.lower()
    bad_command_shapes = ["python scripts/", "cd models/", "../.cache", "/tmp/"]
    for bad in bad_command_shapes:
        if bad in text:
            raise AssertionError(
                f"{path}: stale reproducibility command shape contains {bad!r}"
            )

    required_terms: list[str | tuple[str, ...]] = [
        "Workflow order:",
        "download",
        ("reference", "golden"),
        "pytest",
    ]
    if path.parent.name in PROMPT_ONLY_SLUGS:
        required_terms.extend([("prompt configuration", "save_pretrained"), "smoke"])
        if "convert checkpoints" in lower:
            raise AssertionError(
                f"{path}: prompt-only REPRODUCING.md must not mention converting checkpoints"
            )
    elif path.parent.name in CODE_ONLY_SLUGS:
        required_terms.extend(["from_pretrained", "smoke"])
    else:
        required_terms.extend(["convert", "from_pretrained"])

    for term in required_terms:
        alternatives = (term,) if isinstance(term, str) else term
        position = max(lower.find(alternative.lower()) for alternative in alternatives)
        if position == -1:
            raise AssertionError(f"{path}: missing reproducibility step {term!r}")

    if path.parent.name in {"coarse-to-fine", "layoutganpp"}:
        expected = (
            "Workflow order: download assets, generate references, convert checkpoints, "
            "run parity checks, then smoke-test local loading."
        )
        if expected not in text:
            raise AssertionError(
                f"{path}: reproducibility workflow must state reference -> conversion -> parity order"
            )


def assert_reproducing_documents(
    paths: list[Path], baseline_path: Path, repo_root: Path
) -> None:
    """Check legacy guides against their baseline and require the new contract otherwise."""
    baseline = read_entry_baseline(baseline_path)
    documents = {path.relative_to(repo_root).as_posix(): path for path in paths}
    stale = sorted(baseline - documents.keys())
    if stale:
        raise AssertionError("stale legacy entries:\n" + "\n".join(stale))

    for relative_path, path in documents.items():
        text = path.read_text(encoding="utf-8")
        if relative_path in baseline:
            assert_reproducing_commands(path, text)
            try:
                assert_reproducing_contract(path, text, repo_root)
            except AssertionError:
                _assert_package_scripts(path.parent, repo_root)
            else:
                raise AssertionError(f"{path}: stale legacy entry; remove it")

            continue

        assert_reproducing_contract(path, text, repo_root)


def assert_reproducing_contract(path: Path, text: str, repo_root: Path) -> None:
    """Require ordered section commands and their canonical shell entry points."""
    steps = _steps(path.parent.name)
    expected = ["Prerequisites", *steps, "Results and Limitations"]
    sections = _h2_sections(text, expected)
    headings = [heading for heading, _ in sections]
    section_map = dict(sections)
    _require(
        headings == expected
        and all(any(line.strip() for line in body) for _, body in sections),
        f"{path}: H2 headings must be ordered and nonempty",
    )

    table = _step_table(path, section_map["Prerequisites"], steps)
    for step in steps:
        availability = table[step][1]
        body = section_map[step]
        fences = _fences(body)
        executable = [fence for fence in fences if fence[0] in {"bash", "sh", "shell"}]
        script = path.parent / "reproduce" / _script_name(step)
        if availability == "Runnable":
            _require(
                len(executable) == 1 and executable[0][0] == "bash",
                f"{path}: {step} needs one tagged bash command fence",
            )

            _assert_step_command(path, script, executable[0][1])
        else:
            _require(
                availability.startswith(("Blocked:", "Not applicable:")),
                f"{path}: invalid availability for {step}",
            )

            reasons = [
                line.strip()
                for line in iter_unfenced_lines("\n".join(body))
                if line.strip()
            ]
            _require(
                len(reasons) == 1
                and re.match(r"^(Blocked|Not applicable): .+[.!]$", reasons[0])
                is not None
                and availability.split(":", 1)[0] == reasons[0].split(":", 1)[0]
                and not executable
                and not script.exists()
                and not script.is_symlink(),
                f"{path}: invalid blocked or unavailable step {step}",
            )

    _assert_package_scripts(path.parent, repo_root)


def _steps(slug: str) -> list[str]:
    steps = ["Get Assets", "Check Data", "Generate References"]
    if slug in PROMPT_ONLY_SLUGS:
        steps.append("Save Prompt Configuration")
    elif slug not in CODE_ONLY_SLUGS:
        steps.append("Convert Checkpoints")

    return [*steps, "Smoke-Test Loading", "Run Parity Checks"]


def _script_name(step: str) -> str:
    return f"{step.lower().replace(' ', '-')}.sh"


def _h2_sections(text: str, expected: list[str]) -> list[tuple[str, list[str]]]:
    lines = list(iter_markdown_lines(text))
    headings = []
    for index, line in enumerate(lines):
        if (
            line.in_fence
            or not line.text.lstrip().startswith("##")
            or line.text.lstrip().startswith("###")
        ):
            continue

        if not line.text.startswith("## "):
            raise AssertionError(
                f"unrecognized H2-like section line {line.text!r}; expected `## <section name>`"
            )

        heading = line.text[3:].rstrip(" ")
        if heading not in expected:
            raise AssertionError(
                f"unrecognized reproduction section {heading!r}; expected one of {expected!r}"
            )

        headings.append((index, heading))

    ends = [index for index, _ in headings[1:]] + [len(lines)]
    return [
        (heading, [line.text for line in lines[index + 1 : end]])
        for (index, heading), end in zip(headings, ends)
    ]


def _fences(lines: list[str]) -> list[tuple[str, str]]:
    return [
        (
            info.strip().split(maxsplit=1)[0].lower() if info.strip() else "",
            "\n".join(body),
        )
        for info, body in iter_fenced_blocks("\n".join(lines))
    ]


def _step_table(path: Path, lines: list[str], steps: list[str]) -> dict[str, list[str]]:
    source_lines = list(iter_markdown_lines("\n".join(lines)))
    table_rows = [
        (index, split_markdown_row(line.text))
        for index, line in enumerate(source_lines)
        if not line.in_fence and line.text.strip().startswith("|")
    ]
    rows = [row for _, row in table_rows]
    _require(
        any(tuple(row) == STEP_TABLE_HEADER for row in rows),
        f"{path}: Prerequisites needs the step and resource table",
    )

    header_index = next(
        index for index, row in enumerate(rows) if tuple(row) == STEP_TABLE_HEADER
    )
    header_line = table_rows[header_index][0]
    expected_row_count = len(steps) + 2
    table_line_numbers = [
        line_number
        for line_number, _ in table_rows[
            header_index : header_index + expected_row_count
        ]
    ]
    _require(
        table_line_numbers
        == list(range(header_line, header_line + expected_row_count)),
        f"{path}: step table rows must be adjacent",
    )

    separator = rows[header_index + 1] if header_index + 1 < len(rows) else []
    _require(
        len(separator) == len(STEP_TABLE_HEADER)
        and all(re.fullmatch(r":?-+:?", cell) for cell in separator),
        f"{path}: step table needs a valid Markdown separator row",
    )

    data = rows[header_index + 2 :]
    _require(
        not any(len(row) != 5 or not all(row) for row in data)
        and [row[0] for row in data] == steps,
        f"{path}: step table rows must match the section order and be complete",
    )

    return {row[0]: row for row in data}


def _assert_step_command(path: Path, script: Path, command_text: str) -> None:
    logical_lines = [
        line.strip()
        for line in command_text.replace("\\\n", " ").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    _require(
        len(logical_lines) == 1
        and re.search(r"`|\$\(|(?:&&|\|\||[|;&<>])", logical_lines[0]) is None,
        f"{path}: a step must contain one shell command",
    )

    try:
        tokens = shlex.split(logical_lines[0], comments=True, posix=False)
    except ValueError as exc:
        raise AssertionError(f"{path}: malformed shell command") from exc

    expected_path = script.relative_to(path.parents[2]).as_posix()
    _require(
        len(tokens) >= 2
        and tokens[:2] == ["bash", expected_path]
        and all(re.fullmatch(r'"\$[A-Z_][A-Z0-9_]*"', token) for token in tokens[2:]),
        f"{path}: expected canonical script command bash {expected_path} "
        "with optional quoted variable arguments",
    )

    _assert_script(script, path.parent.name, path.parents[2])


def _assert_package_scripts(package: Path, repo_root: Path) -> None:
    slug = package.name
    allowed = {_script_name(step) for step in _steps(slug)}
    for script in (package / "reproduce").glob("*.sh"):
        _require(
            script.name in allowed,
            f"{script}: unknown reproduction entry-point filename",
        )
        _assert_script(script, slug, repo_root)


def _assert_script(
    path: Path,
    slug: str,
    repo_root: Path,
) -> None:
    package = repo_root / "models" / slug
    _require(
        path.is_file() and path.resolve().is_relative_to(package.resolve()),
        f"{path}: missing script or package-escaping symlink",
    )

    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    _require(
        bool(lines) and lines[0] == "#!/usr/bin/env bash",
        f"{path}: require the Bash shebang",
    )

    result = subprocess.run(
        ["bash", "-n", str(path)], capture_output=True, text=True, check=False
    )
    _require(result.returncode == 0, f"{path}: bash -n failed: {result.stderr.strip()}")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
