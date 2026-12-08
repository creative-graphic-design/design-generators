"""Reproducibility links and command contracts."""

from __future__ import annotations

import re
import shlex
import subprocess
from pathlib import Path

from markdown_it import MarkdownIt

from devharness.baselines import read_entry_baseline
from devharness.markdown import iter_fenced_blocks

from .card import section
from .constants import CODE_ONLY_SLUGS, PROMPT_ONLY_SLUGS

STEP_TABLE_HEADER = (
    "Step",
    "Availability and required inputs",
    "Runtime and extras",
    "Resources and evidence",
    "Outputs",
)
STEP_ORDER_OVERRIDES = {
    "lace": (
        "Get Assets",
        "Check Data",
        "Generate References",
        "Run Parity Checks",
        "Convert Checkpoints",
        "Smoke-Test Loading",
    ),
}
ORIGINAL_REPRODUCING_PATHS = frozenset(
    {
        "models/basnet/REPRODUCING.md",
        "models/birefnet/REPRODUCING.md",
        "models/canvas-vae/REPRODUCING.md",
        "models/cgb-dm/REPRODUCING.md",
        "models/coarse-to-fine/REPRODUCING.md",
        "models/collage-diffusion/REPRODUCING.md",
        "models/dlt/REPRODUCING.md",
        "models/ds-gan/REPRODUCING.md",
        "models/flex-dm/REPRODUCING.md",
        "models/housegan/REPRODUCING.md",
        "models/lace/REPRODUCING.md",
        "models/lama/REPRODUCING.md",
        "models/layousyn/REPRODUCING.md",
        "models/layout-action/REPRODUCING.md",
        "models/layout-corrector/REPRODUCING.md",
        "models/layout-detr/REPRODUCING.md",
        "models/layout-diffusion/REPRODUCING.md",
        "models/layout-dm/REPRODUCING.md",
        "models/layout-fid/REPRODUCING.md",
        "models/layout-flow/REPRODUCING.md",
        "models/layout-gpt/REPRODUCING.md",
        "models/layout-vae/REPRODUCING.md",
        "models/layoutformerpp/REPRODUCING.md",
        "models/layoutganpp/REPRODUCING.md",
        "models/layoutprompter/REPRODUCING.md",
        "models/ltnet/REPRODUCING.md",
        "models/mvanet/REPRODUCING.md",
        "models/parse-then-place/REPRODUCING.md",
        "models/pixel-vae/REPRODUCING.md",
        "models/posterllama/REPRODUCING.md",
        "models/posterllava/REPRODUCING.md",
        "models/postero/REPRODUCING.md",
        "models/radm/REPRODUCING.md",
        "models/ralf/REPRODUCING.md",
        "models/sawna/REPRODUCING.md",
        "models/smarttext/REPRODUCING.md",
        "models/structure-diffusion/REPRODUCING.md",
        "models/tkg-dm/REPRODUCING.md",
    }
)


def _assert_original_baseline_subset(baseline: set[str]) -> None:
    added = sorted(baseline - ORIGINAL_REPRODUCING_PATHS)
    if added:
        raise AssertionError(
            "unknown legacy baseline entries; only original paths may remain:\n"
            + "\n".join(added)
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
    _assert_original_baseline_subset(baseline)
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
        f"{path}: unrecognized or missing H2 section; expected {expected!r}",
    )

    table = _step_table(path, section_map["Prerequisites"], steps)
    for step in steps:
        availability = table[step][1]
        body = section_map[step]
        fences = _fences(body)
        executable = [fence for fence in fences if fence[0] == "bash"]
        script = path.parent / "reproduce" / _script_name(step)
        availability_type, separator, details = availability.partition("; ")
        if availability_type == "Runnable":
            _require(
                not separator or bool(details.strip()),
                f"{path}: invalid availability for {step}",
            )

            _require(
                len(executable) == 1
                and all(fence[0] in {"bash", "text"} for fence in fences),
                f"{path}: {step} needs one tagged bash command fence",
            )

            _assert_step_command(path, script, executable[0][1])
        else:
            _require(
                availability.startswith(("Blocked:", "Not applicable:")),
                f"{path}: invalid availability for {step}",
            )

            status = availability.split(":", 1)[0]
            reason = _reason_paragraph("\n".join(body), status)
            _require(
                reason is not None
                and availability.startswith(f"{status}:")
                and all(fence[0] == "text" for fence in fences)
                and not script.exists()
                and not script.is_symlink(),
                f"{path}: invalid blocked or unavailable step {step}",
            )

    _assert_package_scripts(path.parent, repo_root)


def _steps(slug: str) -> list[str]:
    override = STEP_ORDER_OVERRIDES.get(slug)
    if override is not None:
        return list(override)

    steps = ["Get Assets", "Check Data", "Generate References"]
    if slug in PROMPT_ONLY_SLUGS:
        steps.append("Save Prompt Configuration")
    elif slug not in CODE_ONLY_SLUGS:
        steps.append("Convert Checkpoints")

    return [*steps, "Smoke-Test Loading", "Run Parity Checks"]


def _script_name(step: str) -> str:
    return f"{step.lower().replace(' ', '-')}.sh"


def _h2_sections(text: str, expected: list[str]) -> list[tuple[str, list[str]]]:
    lines = text.splitlines()
    tokens = _markdown_parser().parse(text)
    headings: list[tuple[str, int, int]] = []
    h2_lines: set[int] = set()
    fenced_lines: set[int] = set()
    for token_index, token in enumerate(tokens):
        if token.type == "fence" and token.map is not None:
            fenced_lines.update(range(token.map[0], token.map[1]))

        if token.type != "heading_open" or token.tag != "h2":
            continue

        inline = tokens[token_index + 1]
        if inline.type != "inline" or token.map is None:
            raise AssertionError(
                "H2 section token is missing inline content or source map"
            )

        heading_line = token.map[0]
        if not lines[heading_line].startswith("## "):
            raise AssertionError(
                f"H2 section must start with '## ' at column one on line {heading_line + 1}"
            )

        heading = inline.content
        if heading not in expected:
            raise AssertionError(
                f"unrecognized reproduction section {heading!r}; expected one of {expected!r}"
            )

        h2_lines.add(heading_line)
        headings.append((heading, token.map[0], token.map[1]))

    for line_number, line in enumerate(lines):
        if (
            line.startswith("##")
            and line_number not in fenced_lines
            and line_number not in h2_lines
        ):
            raise AssertionError(
                f"malformed H2-like line outside a fence at line {line_number + 1}"
            )

    return [
        (
            heading,
            lines[
                body_start : headings[index + 1][1]
                if index + 1 < len(headings)
                else len(lines)
            ],
        )
        for index, (heading, _, body_start) in enumerate(headings)
    ]


def _fences(lines: list[str]) -> list[tuple[str, str]]:
    return [
        (
            info.strip().split(maxsplit=1)[0].lower() if info.strip() else "",
            "\n".join(body),
        )
        for info, body in iter_fenced_blocks("\n".join(lines))
    ]


def _markdown_parser() -> MarkdownIt:
    return MarkdownIt("commonmark").enable("table")


def _reason_paragraph(text: str, status: str) -> str | None:
    tokens = _markdown_parser().parse(text)
    if any(
        token.level == 0
        and token.type not in {"paragraph_open", "inline", "paragraph_close", "fence"}
        for token in tokens
    ):
        return None

    paragraphs = [
        tokens[index + 1].content
        for index, token in enumerate(tokens[:-1])
        if token.type == "paragraph_open" and tokens[index + 1].type == "inline"
    ]
    if len(paragraphs) != 1:
        return None

    paragraph = paragraphs[0]
    punctuation = [character for character in paragraph if character in ".!?"]
    if (
        not paragraph.startswith(f"{status}: ")
        or len(punctuation) != 1
        or paragraph[-1:] not in {".", "!", "?"}
    ):
        return None

    return paragraph


def _step_table(path: Path, lines: list[str], steps: list[str]) -> dict[str, list[str]]:
    text = "\n".join(lines)
    tokens = _markdown_parser().parse(text)
    tables: list[tuple[list[int], list[list[str]]]] = []
    index = 0
    while index < len(tokens):
        table_token = tokens[index]
        table_map = table_token.map
        if table_token.type != "table_open" or table_map is None:
            index += 1
            continue

        rows: list[list[str]] = []
        current: list[str] | None = None
        index += 1
        while index < len(tokens) and tokens[index].type != "table_close":
            token = tokens[index]
            if token.type == "tr_open":
                current = []
            elif token.type == "inline" and current is not None:
                current.append(token.content)
            elif token.type == "tr_close" and current is not None:
                rows.append(current)
                current = None

            index += 1

        tables.append((table_map, rows))
        index += 1

    matching = [
        (table_map, rows)
        for table_map, rows in tables
        if rows and tuple(rows[0]) == STEP_TABLE_HEADER
    ]
    _require(
        len(matching) == 1,
        f"{path}: Prerequisites needs one valid step and resource table",
    )
    table_map, rows = matching[0]
    _require(
        table_map[1] - table_map[0] == len(steps) + 2,
        f"{path}: step table rows must be adjacent",
    )

    data = rows[1:]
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

    leading_comments: list[str] = []
    first_command = ""
    for line in lines[1:]:
        stripped = line.strip()
        if not stripped or line.lstrip().startswith("#"):
            leading_comments.append(line)
            continue

        first_command = stripped
        break

    header = "\n".join(leading_comments)
    expected_file = path.relative_to(repo_root).as_posix()
    file_tag = re.search(r"(?m)^\s*#\s*@file[ \t]+([^\s]+)\s*$", header)
    _require(
        file_tag is not None and file_tag.group(1) == expected_file,
        f"{path}: leading comments need the canonical @file path {expected_file}",
    )
    _require(
        re.search(r"(?m)^\s*#\s*@brief[ \t]+\S.*$", header) is not None,
        f"{path}: leading comments need a nonempty @brief",
    )
    description = re.search(r"(?m)^[ \t]*#[ \t]*@description(?:[ \t]+(.*))?$", header)
    if description is None:
        raise AssertionError(f"{path}: leading comments need @description")

    description_body = description.group(1) or ""
    for comment in header.splitlines()[header[: description.start()].count("\n") + 1 :]:
        if re.match(r"^\s*#\s*@", comment):
            break

        description_body += "\n" + re.sub(r"^\s*#\s?", "", comment)

    _require(
        bool(description_body.strip()),
        f"{path}: @description needs nonempty comment text",
    )
    _require(
        first_command == "set -Eeuo pipefail",
        f"{path}: first command must be set -Eeuo pipefail",
    )

    result = subprocess.run(
        ["bash", "-n", str(path)], capture_output=True, text=True, check=False
    )
    _require(result.returncode == 0, f"{path}: bash -n failed: {result.stderr.strip()}")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
