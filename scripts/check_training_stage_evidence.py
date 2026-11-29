"""Validate training evidence formats and new full-run checkpoint claims.

The checker does not execute recorded commands, hash artifact contents, or scan
README and model-card claims.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote, urlsplit

import yaml
from devharness.baselines import (
    diff_entry_baseline,
    print_entries,
    read_entry_baseline,
    write_entry_baseline,
)
from devharness.markdown import (
    is_table_delimiter,
    iter_heading_sections,
    iter_unfenced_lines,
    split_markdown_row,
)

ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = ROOT / "scripts" / "training_stage_evidence_baseline.txt"
CHECKPOINT_GATE_BASELINE_RELATIVE_PATH = (
    Path("scripts") / "training_s5_checkpoint_gate_baseline.txt"
)
TRAINING_GLOB = "models/*/TRAINING.md"
STAGES = ("S0", "S1", "S2", "S3", "S4", "S5")
STAGE_STATUSES = {"pending", "in-progress", "complete"}
S5_COMMAND_BLANKS = {"gpu-index", "gpu-id", "your cache root", "your audit venv"}
S5_COMMAND_PLACEHOLDER_RE = re.compile(r"<([^<>]*)>")
S5_COMMAND_SHELL_VARIABLE_RE = re.compile(
    r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)(?:[^}]*)\}|([A-Za-z_][A-Za-z0-9_]*))"
)
S5_COMMAND_LOOP_RE = re.compile(
    r"\bfor\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\s+([^;]+);\s*do\b"
)
S5_COMMAND_ASSIGNMENT_RE = re.compile(
    r"""(?:^|[;\s'\"])(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(?:'([^']*)'|"([^"]*)"|([^\s;&'\"]+))"""
)
S5_COMMAND_EMPTY_ASSIGNMENT_RE = re.compile(
    r"""(?:^|[;\s'\"])(?:export\s+)?[A-Za-z_][A-Za-z0-9_]*=(?=$|[\s;])"""
)
S5_COMMAND_LOCAL_PATH_SUFFIXES = ("_DIR", "_ROOT", "_VENV", "_TREE")
MISSING_SECTION_STAGE = "*"
PENDING_VALUES = {
    "",
    "-",
    "n/a",
    "na",
    "not recorded",
    "not run",
    "none",
    "pending",
    "placeholder",
    "tbd",
    "todo",
    "<repo/cache-relative path or project issue/pr url>",
}
COMMAND_STARTERS = (
    "./",
    "CUDA_VISIBLE_DEVICES=",
    "PARITY_REQUIRE=",
    "bash ",
    "cd ",
    "git ",
    "make ",
    "python ",
    "pytest ",
    "traingen fit",
    "uv ",
)
ARTIFACT_PREFIXES = (
    ".cache/",
    "docs/",
    "lib/",
    "models/",
    "scripts/",
    "tests/",
    "vendor/",
)
GITHUB_ARTIFACT_PREFIX = "https://github.com/creative-graphic-design/design-generators/"
EVALUATION_PATH_PARITY_MARKER = "evaluation-path-parity"
REPRODUCTION_RESULTS_HEADING = "Reproduction Results"
CLAUSE_BOUNDARY_RE = re.compile(r"[.!?](?=\s)")
CLAIM_GAP = r"(?:(?![.!?]\s).){0,160}"
NEGATED_CLAIM_RE = re.compile(
    r"\b(?:pending|not claimed|not yet claimed|no s-?5|no stage\s*5)\b",
    re.IGNORECASE,
)
POSITIVE_CLAIM_RE = re.compile(
    r"\b(?:accepted|achieved|complete|equivalent|evaluated|passed|reproduced)\b",
    re.IGNORECASE,
)
CLAIM_PATTERNS = (
    re.compile(
        r"\b(?:s-?5|stage\s*5)\b"
        + CLAIM_GAP
        + r"\b(?:accepted|achieved|complete|equivalent|evaluated|reproduced|verdict)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\btraining-seed\s+n\s*=\s*\d+\b", re.IGNORECASE),
    re.compile(r"\btraining reproduction is achieved\b", re.IGNORECASE),
    re.compile(r"\bstatistically equivalent\b", re.IGNORECASE),
    re.compile(
        r"\bfull[- ]run\b"
        + CLAIM_GAP
        + r"\b(?:comparison|evidence|statistical|verdict)\b"
        + CLAIM_GAP
        + r"\b(?:accepted|achieved|complete|equivalent|evaluated|passed|reproduced)\b",
        re.IGNORECASE,
    ),
)
CHECKPOINT_SMOKE_VIOLATION = (
    "new or changed S5 claim lacks bounded production checkpoint evidence"
)
CHECKPOINT_SMOKE_START = datetime.fromisoformat("2026-10-26T14:08:00+09:00")
FULL_RUN_STEP_RE = re.compile(r"\bsaved training step=(\d+)\b")
MANIFEST_LAUNCHED_AT_RE = re.compile(r"\bmanifest launched_at=([^;\s|]+)")
SOURCE_COMMIT_RE = re.compile(r"\bsource_commit=([0-9a-fA-F]{40}|[0-9a-fA-F]{64})\b")


@dataclass(frozen=True)
class StageEvidence:
    """One machine-readable training stage evidence row."""

    stage: str
    command: str
    artifact: str
    result: str
    status: str = ""
    checkpoint_smoke_command: str = ""
    full_run_config: str = ""
    checkpoint_path: str = ""
    checkpoint_sha256: str = ""

    @property
    def is_complete(self) -> bool:
        """Return whether the row carries non-placeholder evidence."""
        artifact_is_complete = is_artifact_path(self.artifact)
        if self.stage == "S5":
            artifact_is_complete = s5_artifact_paths_are_valid(
                *parse_s5_artifact_paths(self.artifact)
            )

        return (
            is_rerunnable_command(self.command)
            and artifact_is_complete
            and not is_pending_or_placeholder(self.result)
        )


@dataclass(frozen=True)
class StageEvidenceViolation:
    """A training stage evidence violation."""

    path: str
    stage: str
    reason: str

    def as_baseline_entry(self) -> str:
        """Return a stable baseline entry for this violation."""
        return f"{self.path}\t{self.stage}\t{self.reason}"


def normalize_value(value: str) -> str:
    """Normalize a Markdown table cell value for placeholder checks."""
    return re.sub(r"\s+", " ", value.strip().strip("`")).lower()


def normalize_header(value: str) -> str:
    """Normalize a Markdown table header."""
    normalized = re.sub(r"[^a-z0-9]+", "", value.strip().strip("`").lower())
    return "artifact" if normalized == "artifactandsha256" else normalized


def is_pending_or_placeholder(value: str) -> bool:
    """Return whether a cell carries no recorded evidence."""
    normalized = normalize_value(value)
    return normalized in PENDING_VALUES or (
        normalized.startswith("<") and normalized.endswith(">")
    )


def unquote_cell(value: str) -> str:
    """Return a Markdown table cell without simple code-span quoting."""
    return value.strip().strip("`").strip()


def is_rerunnable_command(value: str) -> bool:
    """Return whether a stage command cell looks directly rerunnable."""
    command = unquote_cell(value)
    normalized = normalize_value(command)
    if normalized in PENDING_VALUES:
        return False

    while True:
        assignment = re.match(
            r"[A-Za-z_][A-Za-z0-9_]*=(?:<[^>]*>|'[^']*'|\"[^\"]*\"|\S*)\s+",
            command,
        )
        if assignment is None:
            break

        command = command[assignment.end() :]

    if command.startswith(COMMAND_STARTERS):
        return True

    return bool(
        re.match(r"""(["'])\$[A-Za-z_][A-Za-z0-9_]*/bin/python\1(?:\s|$)""", command)
    )


def is_artifact_path(value: str) -> bool:
    """Return whether an artifact cell is repo-relative or cache-relative."""
    if ";" in value:
        return all(is_artifact_path(part) for part in value.split(";"))

    quoted_paths = re.findall(r"`([^`]+)`", value)
    if quoted_paths:
        remainder = re.sub(r"`[^`]+`", "", value).strip()
        if remainder:
            return False

        return all(is_artifact_path(path) for path in quoted_paths)

    artifact = unquote_cell(value)
    normalized = normalize_value(artifact)
    if (
        normalized in PENDING_VALUES
        or " " in artifact
        or has_unresolved_placeholder(artifact)
        or has_artifact_path_traversal(artifact)
    ):
        return False
    if artifact.endswith("/TRAINING.md"):
        return False
    return artifact.startswith(ARTIFACT_PREFIXES) or artifact.startswith(
        GITHUB_ARTIFACT_PREFIX
    )


def has_concrete_artifact_path(value: str) -> bool:
    """Return whether an artifact cell includes any concrete path component."""
    for part in value.split(";"):
        candidate = part.strip().strip("`").strip()
        marker, separator, path = candidate.partition(":")
        if marker.strip().lower() == EVALUATION_PATH_PARITY_MARKER and separator:
            candidate = path.strip().strip("`").strip()

        if is_artifact_path(candidate):
            return True

    return False


def has_artifact_path_traversal(value: str) -> bool:
    """Return whether a repository or GitHub artifact path traverses upward."""
    path = urlsplit(value).path if value.startswith(GITHUB_ARTIFACT_PREFIX) else value
    while True:
        decoded_path = unquote(path)
        if decoded_path == path:
            return ".." in path.split("/")

        path = decoded_path


def has_unresolved_placeholder(value: str) -> bool:
    """Return whether a value still contains a template placeholder."""
    return re.search(r"<[^>]+>", value) is not None


def has_invalid_s5_command_placeholder(value: str) -> bool:
    """Return whether an S5 command uses a disallowed placeholder form."""
    command = unquote_cell(value).replace(r"\|", "|")
    matches = list(S5_COMMAND_PLACEHOLDER_RE.finditer(command))
    remainder = S5_COMMAND_PLACEHOLDER_RE.sub("", command)
    if "<" in remainder or ">" in remainder:
        return True

    for match in matches:
        placeholder = match.group(1)
        if placeholder in S5_COMMAND_BLANKS:
            continue

        if re.fullmatch(r"[^<>\s|]+(?:\|[^<>\s|]+)+", placeholder):
            continue

        return True

    return False


def has_invalid_s5_command_shell_variable(value: str) -> bool:
    """Return whether a shell variable is neither assigned nor machine-specific."""
    command = unquote_cell(value).replace(r"\|", "|")
    if S5_COMMAND_EMPTY_ASSIGNMENT_RE.search(command):
        return True

    assignments: dict[str, list[tuple[int, list[str]]]] = {}
    for match in S5_COMMAND_ASSIGNMENT_RE.finditer(command):
        assignment_value = next(
            (group for group in match.groups()[1:] if group is not None), ""
        )
        if "$(" in assignment_value or "`" in assignment_value:
            return True

        assignments.setdefault(match.group(1), []).append(
            (match.end(), [assignment_value])
        )

    for match in S5_COMMAND_LOOP_RE.finditer(command):
        assignments.setdefault(match.group(1), []).append(
            (match.end(), match.group(2).split())
        )

    for match in S5_COMMAND_SHELL_VARIABLE_RE.finditer(command):
        name = match.group(1) or match.group(2)
        preceding_assignments = [
            assignment
            for assignment in assignments.get(name, [])
            if assignment[0] <= match.start()
        ]
        if preceding_assignments:
            assigned_values = max(preceding_assignments, key=lambda item: item[0])[1]
            if not assigned_values or any(not item.strip() for item in assigned_values):
                return True

            if "SEED" in name.upper():
                if any(
                    re.fullmatch(r"-?\d+", item) is None for item in assigned_values
                ):
                    return True

            continue

        if "SEED" in name.upper():
            return True

        if (
            name == "GPU"
            or name.endswith("_GPU")
            or name.endswith(S5_COMMAND_LOCAL_PATH_SUFFIXES)
        ):
            continue

        return True

    return False


def is_not_yet_marker(value: str) -> bool:
    """Return whether a value explicitly records unfinished work."""
    if is_pending_or_placeholder(value) or has_unresolved_placeholder(value):
        return True

    normalized = normalize_value(value)
    return normalized.startswith(
        (
            "pending",
            "not yet",
            "not-yet",
            "not run",
            "not-run",
            "in progress",
            "in-progress",
            "blocked",
            "waiting",
        )
    )


def artifact_path_exists_if_tracked(value: str, root: Path) -> bool:
    """Check repository paths on disk while leaving cache paths and URLs local-only."""
    if ";" in value:
        return all(
            artifact_path_exists_if_tracked(part, root) for part in value.split(";")
        )

    quoted_paths = re.findall(r"`([^`]+)`", value)
    if quoted_paths:
        remainder = re.sub(r"`[^`]+`", "", value).strip()
        return not remainder and all(
            artifact_path_exists_if_tracked(path, root) for path in quoted_paths
        )

    artifact = unquote_cell(value)
    if artifact.startswith(".cache/") or artifact.startswith(GITHUB_ARTIFACT_PREFIX):
        return True

    if not artifact.startswith(ARTIFACT_PREFIXES):
        return False

    artifact_path = Path(artifact)
    return (
        not artifact_path.is_absolute()
        and ".." not in artifact_path.parts
        and (root / artifact_path).is_file()
        and is_tracked_file(root, artifact_path)
    )


def repository_config_exists(value: str, package: str, root: Path) -> bool:
    """Check that a full-run config is a tracked repository-relative YAML file."""
    config = unquote_cell(value)
    config_path = Path(config)
    return (
        not has_unresolved_placeholder(config)
        and not config_path.is_absolute()
        and ".." not in config_path.parts
        and config_path.parts[:2] == ("models", package)
        and config_path.suffix in {".yaml", ".yml"}
        and "training" in config_path.parts
        and (root / config_path).is_file()
        and is_tracked_file(root, config_path)
    )


def parse_s5_artifact_paths(value: str) -> tuple[str | None, str | None]:
    """Return the manifest path and evaluation-path parity path from an S5 cell."""
    manifest: str | None = None
    parity_path: str | None = None
    parity_seen = False
    parts = [part.strip().strip("`").strip() for part in value.strip().split(";")]
    if not parts or any(not part for part in parts):
        return None, None

    for cleaned in parts:
        marker, _separator, path = cleaned.partition(":")
        if marker.strip().lower() == EVALUATION_PATH_PARITY_MARKER:
            if parity_seen:
                return None, None

            parity_seen = True
            parity_path = path.strip().strip("`").strip() or None
            continue

        if cleaned:
            if manifest is not None:
                return None, None

            manifest = cleaned

    return manifest, parity_path


def s5_artifact_paths_are_valid(manifest: str | None, parity_path: str | None) -> bool:
    """Return whether parsed S5 artifact paths satisfy the artifact contract."""
    return (
        manifest is not None
        and parity_path is not None
        and is_artifact_path(manifest)
        and (
            manifest.startswith(ARTIFACT_PREFIXES)
            or manifest.startswith(GITHUB_ARTIFACT_PREFIX)
        )
        and Path(manifest).name == "manifest.json"
        and is_artifact_path(parity_path)
        and parity_path != manifest
    )


def section_named(text: str, heading_name: str) -> str:
    """Return the content for the first matching Markdown heading."""
    for heading, lines in iter_heading_sections(text):
        if heading.lower() == heading_name.lower():
            return "\n".join(lines)
    return ""


def has_reproduction_results_heading(text: str) -> bool:
    """Return whether TRAINING.md contains the required results heading."""
    for heading, _ in iter_heading_sections(text):
        if heading.lower().startswith(REPRODUCTION_RESULTS_HEADING.lower()):
            return True
    return False


def claim_text(text: str) -> str:
    """Return whole-document text normalized for claim matching."""
    return re.sub(r"\s+", " ", text).strip()


def clause_around_match(text: str, start: int, end: int) -> str:
    """Return the punctuation-delimited clause containing a regex match."""
    left_boundary = 0
    for match in CLAUSE_BOUNDARY_RE.finditer(text, 0, start):
        left_boundary = match.end()
    right_match = CLAUSE_BOUNDARY_RE.search(text, end)
    right_boundary = len(text) if right_match is None else right_match.start()
    return text[left_boundary:right_boundary].strip()


def has_s5_claim(text: str) -> bool:
    """Return whether the document claims full training run results."""
    return bool(s5_claim_clauses(text))


def s5_claim_clauses(text: str) -> tuple[str, ...]:
    """Return the clauses that contain full-run claims."""
    normalized = claim_text(text)
    clauses = []
    for pattern in CLAIM_PATTERNS:
        for match in pattern.finditer(normalized):
            clause = clause_around_match(normalized, match.start(), match.end())
            if NEGATED_CLAIM_RE.search(clause):
                if POSITIVE_CLAIM_RE.search(match.group(0)):
                    clauses.append(clause)
                continue
            clauses.append(clause)
    return tuple(sorted(clauses))


def s5_record_signature(text: str) -> str:
    """Return a stable fingerprint for a document's recorded full-run claim."""
    stage_rows = []
    for _heading, evidence, _duplicates in parse_stage_evidence_sections(text):
        row = evidence.get("S5")
        if row is not None:
            stage_rows.append((row.command, row.artifact, row.result))

    payload = json.dumps(
        {"claim_clauses": s5_claim_clauses(text), "stage_rows": stage_rows},
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _parse_stage_evidence_lines(
    heading: str,
    lines: list[str],
) -> list[tuple[dict[str, StageEvidence], set[str]]]:
    """Parse every machine-readable Stage Evidence table in a section."""
    required_headers = {"stage", "command", "artifact", "result"}
    tables = []

    index = 0
    while index < len(lines):
        line = lines[index]
        if not is_stage_evidence_table(heading, lines, index):
            index += 1
            continue
        headers = [normalize_header(cell) for cell in split_markdown_row(line)]
        if not required_headers.issubset(headers):
            index += 1
            continue
        row_start = index + 1
        if row_start < len(lines) and is_table_delimiter(lines[row_start]):
            row_start += 1
        positions = {
            name: headers.index(name)
            for name in ("stage", "command", "artifact", "result")
        }
        optional_positions = {
            name: headers.index(name) if name in headers else None
            for name in (
                "status",
                "checkpointsmokecommand",
                "fullrunconfig",
                "checkpointpath",
                "checkpointsha256",
            )
        }
        evidence: dict[str, StageEvidence] = {}
        duplicates: set[str] = set()

        row_index = row_start
        while row_index < len(lines):
            row = lines[row_index]
            if not row.lstrip().startswith("|"):
                break
            if required_headers.issubset(
                normalize_header(cell) for cell in split_markdown_row(row)
            ):
                break

            if is_table_delimiter(row):
                row_index += 1
                continue
            cells = split_markdown_row(row)
            if len(cells) < len(headers):
                row_index += 1
                continue

            stage = cells[positions["stage"]].strip().upper()
            if stage not in STAGES:
                row_index += 1
                continue

            if stage in evidence:
                duplicates.add(stage)

            evidence[stage] = StageEvidence(
                stage=stage,
                command=cells[positions["command"]],
                artifact=cells[positions["artifact"]],
                result=cells[positions["result"]],
                status=(
                    cells[optional_positions["status"]]
                    if optional_positions["status"] is not None
                    else ""
                ),
                checkpoint_smoke_command=(
                    cells[optional_positions["checkpointsmokecommand"]]
                    if optional_positions["checkpointsmokecommand"] is not None
                    else ""
                ),
                full_run_config=(
                    cells[optional_positions["fullrunconfig"]]
                    if optional_positions["fullrunconfig"] is not None
                    else ""
                ),
                checkpoint_path=(
                    cells[optional_positions["checkpointpath"]]
                    if optional_positions["checkpointpath"] is not None
                    else ""
                ),
                checkpoint_sha256=(
                    cells[optional_positions["checkpointsha256"]]
                    if optional_positions["checkpointsha256"] is not None
                    else ""
                ),
            )
            row_index += 1
        tables.append((evidence, duplicates))
        index = row_index

    return tables


def parse_stage_evidence_sections(
    text: str,
) -> list[tuple[str, dict[str, StageEvidence], set[str]]]:
    """Parse every Stage Evidence section in a training document."""
    sections = []
    for heading, lines in iter_heading_sections(text):
        if not heading.lower().endswith("stage evidence"):
            continue
        for evidence, duplicates in _parse_stage_evidence_lines(heading, lines):
            sections.append((heading, evidence, duplicates))

    return sections


def parse_stage_evidence(
    text: str,
) -> tuple[dict[str, StageEvidence], set[str]]:
    """Parse the first machine-readable Stage Evidence table."""
    for _heading, evidence, duplicates in parse_stage_evidence_sections(text):
        return evidence, duplicates
    return {}, set()


def training_docs(root: Path) -> list[Path]:
    """Return training reproduction documents covered by this check."""
    return sorted(path for path in root.glob(TRAINING_GLOB) if path.is_file())


def training_prose_without_tables(text: str) -> str:
    """Remove tables and fenced code before scanning reader-facing prose."""
    lines = list(iter_unfenced_lines(text))
    prose: list[str] = []
    index = 0
    while index < len(lines):
        if not is_markdown_table_header(lines, index):
            prose.append(lines[index])
            index += 1
            continue

        index += 2
        while index < len(lines) and lines[index].strip():
            if "|" not in lines[index]:
                break

            index += 1

    return "\n".join(prose)


def prose_claim_violation(clauses: tuple[str, ...], requirement: str) -> str:
    """Explain which prose claim needs to match the structured S5 status."""
    hint = 'For unfinished work write "S5 is pending." or "S5 is not claimed.".'
    claim_kind = (
        "S5 prose claim"
        if requirement == "Stage Evidence Status complete"
        else "S5 result claim"
    )
    return f"{claim_kind} requires {requirement}: " + " | ".join(clauses) + ". " + hint


def is_markdown_table_header(lines: list[str], index: int) -> bool:
    """Return whether a row and following delimiter define a Markdown table."""
    if index + 1 >= len(lines) or not is_table_delimiter(lines[index + 1]):
        return False

    headers = split_markdown_row(lines[index])
    return len(headers) > 1 and len(headers) == len(
        split_markdown_row(lines[index + 1])
    )


def is_stage_evidence_table(heading: str, lines: list[str], index: int) -> bool:
    """Return whether a Markdown table with a Stage column is in a Stage Evidence section."""
    if not heading.lower().endswith("stage evidence"):
        return False

    if not is_markdown_table_header(lines, index):
        return False

    headers = {normalize_header(cell) for cell in split_markdown_row(lines[index])}
    return "stage" in headers


def stage_evidence_tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
    """Return headers and rows for every table classified as Stage Evidence."""
    tables = []
    for heading, lines in iter_heading_sections(text):
        index = 0
        while index < len(lines):
            if not is_stage_evidence_table(heading, lines, index):
                index += 1
                continue

            headers = [
                normalize_header(cell) for cell in split_markdown_row(lines[index])
            ]
            row_index = index + 2
            rows = []
            while row_index < len(lines) and lines[row_index].strip():
                if "|" not in lines[row_index]:
                    break

                row = split_markdown_row(lines[row_index])
                if not is_table_delimiter(lines[row_index]):
                    rows.append(row)

                row_index += 1

            tables.append((headers, rows))
            index = row_index

    return tables


def has_stage_evidence_status_column(text: str) -> bool:
    """Return whether every Stage Evidence table declares a Status column."""
    tables = stage_evidence_tables(text)
    return bool(tables) and all("status" in headers for headers, _rows in tables)


def stage_evidence_row_is_complete(
    row: StageEvidence,
    root: Path,
    package: str,
    full_run_evidence: StageEvidence | None = None,
) -> bool:
    """Return whether a completed stage row has its required evidence."""
    if normalize_value(row.status) != "complete":
        return False

    if (
        not is_rerunnable_command(row.command)
        or not is_artifact_path(row.artifact)
        or not artifact_path_exists_if_tracked(row.artifact, root)
        or is_not_yet_marker(row.result)
    ):
        return False

    if row.stage != "S3":
        return True

    if is_pre_rule_full_run_checkpoint(row, full_run_evidence, package, root):
        return True

    smoke_command = unquote_cell(row.checkpoint_smoke_command)
    checkpoint_path = unquote_cell(row.checkpoint_path)
    return (
        is_rerunnable_command(smoke_command)
        and is_artifact_path(checkpoint_path)
        and not has_unresolved_placeholder(checkpoint_path)
        and artifact_path_exists_if_tracked(checkpoint_path, root)
        and re.fullmatch(r"[0-9a-fA-F]{64}", unquote_cell(row.checkpoint_sha256))
        is not None
    )


def complete_s5_evidence_violations(
    path: Path,
    root: Path,
    evidence: dict[str, StageEvidence],
    duplicates: set[str],
) -> list[StageEvidenceViolation]:
    """Validate the full evidence contract after an explicit S5 completion."""
    relative_path = path.relative_to(root).as_posix()
    violations: list[StageEvidenceViolation] = []
    if not has_reproduction_results_heading(path.read_text(encoding="utf-8")):
        violations.append(
            StageEvidenceViolation(
                relative_path,
                MISSING_SECTION_STAGE,
                "S5 result claim requires a Reproduction Results heading",
            )
        )

    for stage in sorted(duplicates):
        violations.append(
            StageEvidenceViolation(
                relative_path,
                stage,
                "stage evidence table contains duplicate rows for this stage",
            )
        )

    for stage in STAGES:
        if stage not in evidence:
            violations.append(
                StageEvidenceViolation(
                    relative_path,
                    stage,
                    "S5 marked complete requires exactly one row for every stage",
                )
            )

    for stage in STAGES[:-1]:
        row = evidence.get(stage)
        if row is None:
            continue

        if normalize_value(row.status) != "complete":
            violations.append(
                StageEvidenceViolation(
                    relative_path,
                    stage,
                    "S5 marked complete requires S0-S4 Status to be complete",
                )
            )
        elif not stage_evidence_row_is_complete(
            row, root, path.parent.name, evidence.get("S5")
        ):
            violations.append(
                StageEvidenceViolation(
                    relative_path,
                    stage,
                    "stage evidence row has a placeholder command, artifact, or result",
                )
            )

    s5 = evidence.get("S5")
    if s5 is None:
        return violations

    config_is_valid = repository_config_exists(
        s5.full_run_config, path.parent.name, root
    )
    manifest, parity_path = parse_s5_artifact_paths(s5.artifact)
    artifact_is_valid = s5_artifact_paths_are_valid(manifest, parity_path)
    if artifact_is_valid:
        artifact_is_valid = artifact_path_exists_if_tracked(
            manifest or "", root
        ) and artifact_path_exists_if_tracked(parity_path or "", root)

    if is_pending_or_placeholder(s5.artifact):
        reason = "stage evidence row has a placeholder command, artifact, or result"
    elif manifest is not None and parity_path is None:
        reason = "S5 artifact must include an evaluation-path parity artifact reference"
    elif manifest is None or parity_path is None or not artifact_is_valid:
        reason = "S5 artifact must cite a repository- or cache-relative manifest.json and evaluation-path parity artifact"
    elif (
        not is_rerunnable_command(s5.command)
        or has_invalid_s5_command_placeholder(s5.command)
        or has_invalid_s5_command_shell_variable(s5.command)
        or is_not_yet_marker(s5.result)
    ):
        reason = "stage evidence row has a placeholder command, artifact, or result"
    elif not config_is_valid:
        reason = "S5 complete evidence requires a checked-in repository-relative full-run config"
    else:
        reason = ""

    if reason:
        violations.append(StageEvidenceViolation(relative_path, "S5", reason))

    return violations


def violations_for_training_doc(path: Path, root: Path) -> list[StageEvidenceViolation]:
    """Return evidence violations for one TRAINING.md.

    S5 artifact diagnostics run before row-completeness diagnostics without
    suppressing a completeness diagnostic for an otherwise valid S5 artifact.
    """
    text = path.read_text(encoding="utf-8")
    relative_path = path.relative_to(root).as_posix()
    evidence_sections = parse_stage_evidence_sections(text)
    stage_tables = stage_evidence_tables(text)
    violations: list[StageEvidenceViolation] = []
    if stage_tables and not has_stage_evidence_status_column(text):
        violations.append(
            StageEvidenceViolation(
                relative_path,
                MISSING_SECTION_STAGE,
                "Stage Evidence table requires a Status column",
            )
        )

    for headers, rows in stage_tables:
        stage_index = headers.index("stage")
        status_index = headers.index("status") if "status" in headers else None
        for cells in rows:
            stage = (
                cells[stage_index].strip().upper() if stage_index < len(cells) else ""
            )
            status = (
                cells[status_index]
                if status_index is not None and status_index < len(cells)
                else ""
            )
            status_is_valid = (
                status_index is not None and normalize_value(status) in STAGE_STATUSES
            )
            if status_index is not None and not status_is_valid:
                violations.append(
                    StageEvidenceViolation(
                        relative_path,
                        stage or "*",
                        "stage evidence status must be pending, in-progress, or complete",
                    )
                )

            if stage != "S5":
                continue

            if status_is_valid and normalize_value(status) == "complete":
                required_s5_headers = {"command", "artifact", "result"}
                if not required_s5_headers.issubset(headers):
                    violations.append(
                        StageEvidenceViolation(
                            relative_path,
                            "S5",
                            "complete S5 row requires Command, Artifact, and Result columns",
                        )
                    )

                continue

            artifact_index = (
                headers.index("artifact") if "artifact" in headers else None
            )
            result_index = headers.index("result") if "result" in headers else None
            artifact = (
                cells[artifact_index]
                if artifact_index is not None and artifact_index < len(cells)
                else ""
            )
            result = (
                cells[result_index]
                if result_index is not None and result_index < len(cells)
                else ""
            )
            if (
                has_concrete_artifact_path(artifact)
                or (
                    not is_pending_or_placeholder(artifact)
                    and not has_unresolved_placeholder(artifact)
                )
                or (
                    not is_pending_or_placeholder(result)
                    and not is_not_yet_marker(result)
                )
            ):
                violations.append(
                    StageEvidenceViolation(
                        relative_path,
                        "S5",
                        "incomplete S5 Status conflicts with a concrete Artifact or completed Result",
                    )
                )

    prose = training_prose_without_tables(text)
    prose_has_s5_claim = has_s5_claim(prose)
    prose_claim_clauses = s5_claim_clauses(prose) if prose_has_s5_claim else ()
    if prose_claim_clauses and not evidence_sections:
        if not has_reproduction_results_heading(text):
            violations.append(
                StageEvidenceViolation(
                    relative_path,
                    MISSING_SECTION_STAGE,
                    "S5 result claim requires a Reproduction Results heading",
                )
            )

        violations.append(
            StageEvidenceViolation(
                relative_path,
                MISSING_SECTION_STAGE,
                "S5 result claim requires a Stage Evidence table: "
                + " | ".join(prose_claim_clauses)
                + '. For unfinished work write "S5 is pending." or "S5 is not claimed.".',
            )
        )
        return violations

    for _heading, evidence, duplicates in evidence_sections:
        s5 = evidence.get("S5")
        s5_is_complete = s5 is not None and normalize_value(s5.status) == "complete"
        if s5_is_complete:
            violations.extend(
                complete_s5_evidence_violations(path, root, evidence, duplicates)
            )

        if prose_claim_clauses and not s5_is_complete and s5 is None:
            violations.append(
                StageEvidenceViolation(
                    relative_path,
                    "S5",
                    prose_claim_violation(
                        prose_claim_clauses, "a complete evidence row for this stage"
                    ),
                )
            )
        elif prose_claim_clauses and not s5_is_complete:
            violations.append(
                StageEvidenceViolation(
                    relative_path,
                    "S5",
                    prose_claim_violation(
                        prose_claim_clauses, "Stage Evidence Status complete"
                    ),
                )
            )

    return violations


def current_entries(root: Path) -> set[str]:
    """Return current violation entries."""
    entries: set[str] = set()
    for path in training_docs(root):
        violations = violations_for_training_doc(path, root)
        entries.update(violation.as_baseline_entry() for violation in violations)

    return entries


def is_bounded_production_checkpoint_smoke(
    evidence: StageEvidence | None,
    full_run_evidence: StageEvidence | None,
    package: str,
    root: Path,
) -> bool:
    """Return whether bounded production-command evidence identifies its checkpoint."""
    if evidence is None or full_run_evidence is None:
        return False

    if not checkpoint_record_matches_full_run_config(
        evidence, full_run_evidence, package, root
    ):
        return False

    command = unquote_cell(evidence.checkpoint_smoke_command)
    try:
        tokens = shlex.split(command)
    except ValueError:
        return False

    argument_start = production_fit_arguments_start(tokens)
    if argument_start is None:
        return False

    arguments = tokens[argument_start:]
    config_values: list[str] = []
    trainer_overrides: dict[str, str] = {}
    index = 0
    while index < len(arguments):
        token = arguments[index]
        if token == "--config":
            if (
                len(config_values) == 1
                or index + 1 >= len(arguments)
                or arguments[index + 1].startswith("-")
            ):
                return False

            config_values.append(arguments[index + 1])
            index += 2
            continue

        if token.startswith("--trainer.") and "=" in token:
            name, value = token.removeprefix("--trainer.").split("=", 1)
            if name in trainer_overrides:
                return False

            trainer_overrides[name] = value
            index += 1
            continue

        return False

    required = {
        "max_epochs": "1",
        "limit_train_batches": "2",
        "limit_val_batches": "2",
    }
    allowed = {*required, "check_val_every_n_epoch"}
    if (
        len(config_values) != 1
        or set(trainer_overrides) - allowed
        or any(trainer_overrides.get(name) != value for name, value in required.items())
        or trainer_overrides.get("check_val_every_n_epoch", "1") != "1"
    ):
        return False

    full_run_config = unquote_cell(full_run_evidence.full_run_config)
    if config_values[0] != full_run_config:
        return False

    return True


def checkpoint_record_matches_full_run_config(
    evidence: StageEvidence | None,
    full_run_evidence: StageEvidence | None,
    package: str,
    root: Path,
    source_commit: str | None = None,
    launched_at: str | None = None,
) -> bool:
    """Return whether the checkpoint record matches the checked-in run config."""
    if evidence is None or full_run_evidence is None:
        return False

    checkpoint_path = unquote_cell(evidence.checkpoint_path)
    checkpoint_sha256 = unquote_cell(evidence.checkpoint_sha256)
    config_path = Path(unquote_cell(full_run_evidence.full_run_config))
    if (
        not is_artifact_path(checkpoint_path)
        or not checkpoint_path.endswith(".ckpt")
        or re.fullmatch(r"[0-9a-fA-F]{64}", checkpoint_sha256) is None
        or config_path.is_absolute()
        or ".." in config_path.parts
        or config_path.parts[:2] != ("models", package)
        or config_path.suffix not in {".yaml", ".yml"}
        or "training" not in config_path.parts
        or not manifest_matches(
            full_run_evidence,
            config_path.as_posix(),
            root,
            source_commit=source_commit,
            launched_at=launched_at,
        )
    ):
        return False

    if not (root / config_path).is_file() or not is_tracked_file(root, config_path):
        return False

    try:
        config_text = (root / config_path).read_text(encoding="utf-8")
    except OSError:
        return False

    return callback_checkpoint_filename_matches(config_text, Path(checkpoint_path).name)


def is_pre_rule_full_run_checkpoint(
    evidence: StageEvidence | None,
    full_run_evidence: StageEvidence | None,
    package: str,
    root: Path,
) -> bool:
    """Return whether a pre-rule run records its own top-k checkpoint."""
    if evidence is None or full_run_evidence is None:
        return False

    if unquote_cell(evidence.checkpoint_smoke_command) != "not required":
        return False

    stage_three_launches = MANIFEST_LAUNCHED_AT_RE.findall(evidence.result)
    stage_five_launches = MANIFEST_LAUNCHED_AT_RE.findall(full_run_evidence.result)
    source_commits = SOURCE_COMMIT_RE.findall(full_run_evidence.result)
    saved_steps = FULL_RUN_STEP_RE.findall(evidence.result)
    if (
        len(stage_three_launches) != 1
        or stage_five_launches != stage_three_launches
        or len(source_commits) != 1
        or len(saved_steps) != 1
    ):
        return False

    launched_at = stage_three_launches[0]
    source_commit = source_commits[0]

    try:
        launch_time = datetime.fromisoformat(launched_at)
    except ValueError:
        return False

    if (
        launch_time.tzinfo is None
        or launch_time.utcoffset() is None
        or launch_time >= CHECKPOINT_SMOKE_START
        or not checkpoint_record_matches_full_run_config(
            evidence,
            full_run_evidence,
            package,
            root,
            source_commit=source_commit,
            launched_at=launched_at,
        )
    ):
        return False

    return True


def production_fit_arguments_start(tokens: list[str]) -> int | None:
    """Return the first argument after the production training command."""
    if any(token in {"&&", "||", ";", "|", ">", "<", "&"} for token in tokens):
        return None

    index = 0
    while index < len(tokens) and re.fullmatch(
        r"[A-Za-z_][A-Za-z0-9_]*=.*", tokens[index]
    ):
        index += 1

    if tokens[index : index + 2] == ["traingen", "fit"]:
        return index + 2

    if tokens[index : index + 4] == ["python", "-m", "traingen.lightning.cli", "fit"]:
        return index + 4

    if tokens[index : index + 2] != ["uv", "run"]:
        return None

    index += 2
    options_with_values = {
        "--config-file",
        "--directory",
        "--env-file",
        "--extra",
        "--package",
        "--project",
        "--python",
        "--with",
    }
    while index < len(tokens):
        token = tokens[index]
        if token == "--":
            index += 1
            break

        if token in options_with_values:
            index += 2
            continue

        if token.startswith("-"):
            index += 1
            continue

        break

    if tokens[index : index + 2] == ["traingen", "fit"]:
        return index + 2

    if tokens[index : index + 4] == ["python", "-m", "traingen.lightning.cli", "fit"]:
        return index + 4

    return None


def is_tracked_file(root: Path, path: Path) -> bool:
    """Return whether Git tracks a repository-relative file."""
    result = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--error-unmatch", "--", path.as_posix()],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def manifest_matches(
    evidence: StageEvidence,
    full_run_config: str,
    root: Path,
    source_commit: str | None = None,
    launched_at: str | None = None,
) -> bool:
    """Match recorded launch values to a manifest when it is locally available."""
    manifest, _parity_path = parse_s5_artifact_paths(evidence.artifact)
    if manifest is None:
        return False

    manifest_path = root / manifest
    if not manifest_path.is_file():
        return True

    try:
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False

    if not isinstance(manifest_data, dict):
        return False

    manifest_config = manifest_data.get("config")
    config_matches = (
        manifest_config == full_run_config
        if isinstance(manifest_config, str)
        else isinstance(manifest_config, dict)
        and manifest_config.get("shipped_source") == full_run_config
    )
    return (
        config_matches
        and (
            source_commit is None or manifest_data.get("source_commit") == source_commit
        )
        and (launched_at is None or manifest_data.get("launched_at") == launched_at)
    )


def callback_checkpoint_filename_matches(
    config_text: str, checkpoint_filename: str
) -> bool:
    """Match a top-k callback save and reject last-only checkpoint files."""
    if re.fullmatch(r"last.*\.ckpt", checkpoint_filename, re.IGNORECASE):
        return False

    try:
        config = yaml.safe_load(config_text) or {}
    except yaml.YAMLError:
        return False

    if not isinstance(config, dict):
        return False

    trainer = config.get("trainer", {})
    if not isinstance(trainer, dict) or trainer.get("enable_checkpointing") is False:
        return False

    callbacks = trainer.get("callbacks") or []
    if not isinstance(callbacks, list):
        return False

    patterns = []
    has_model_checkpoint = False
    for callback in callbacks:
        if not isinstance(callback, dict) or not str(
            callback.get("class_path", "")
        ).endswith("ModelCheckpoint"):
            continue

        has_model_checkpoint = True
        init_args = callback.get("init_args", {})
        if not isinstance(init_args, dict):
            return False

        try:
            save_top_k = int(init_args.get("save_top_k", 1))
        except (TypeError, ValueError):
            return False

        if save_top_k == 0:
            continue

        filename = init_args.get("filename")
        auto_insert_metric_name = bool(init_args.get("auto_insert_metric_name", True))
        patterns.append(
            (
                str(filename) if filename is not None else "{epoch}-{step}",
                auto_insert_metric_name,
            )
        )

    if not has_model_checkpoint:
        patterns.append(("{epoch}-{step}", True))

    return any(
        checkpoint_filename_matches_pattern(pattern, checkpoint_filename, auto_insert)
        for pattern, auto_insert in patterns
    )


def checkpoint_filename_matches_pattern(
    pattern: str, filename: str, auto_insert_metric_name: bool
) -> bool:
    """Match a rendered checkpoint filename against a callback's filename pattern."""
    pattern_parts = re.split(r"(\{[^{}]+\})", pattern)
    rendered = ""
    for part in pattern_parts:
        if part.startswith("{") and part.endswith("}"):
            field = part[1:-1].split(":", 1)[0]
            field_name = rf"(?:{re.escape(field)}=)?" if auto_insert_metric_name else ""
            rendered += field_name + r"[^/]+"
        else:
            rendered += re.escape(part)

    if not pattern.endswith(".ckpt"):
        rendered += r"(?:-v\d+)?\.ckpt"

    return re.fullmatch(rendered, filename) is not None


def checkpoint_gate_entries(root: Path) -> set[str]:
    """Return new S5 claims without bounded checkpoint evidence."""
    baseline_path = root / CHECKPOINT_GATE_BASELINE_RELATIVE_PATH
    grandfathered = (
        read_entry_baseline(baseline_path) if baseline_path.is_file() else set()
    )
    entries: set[str] = set()

    for path in training_docs(root):
        text = path.read_text(encoding="utf-8")
        relative_path = path.relative_to(root).as_posix()
        claimed = has_s5_claim(training_prose_without_tables(text))
        signature_entry = f"{relative_path}\t{s5_record_signature(text)}"
        grandfathered_claim = claimed and signature_entry in grandfathered
        new_claim = claimed and not grandfathered_claim
        sections = parse_stage_evidence_sections(text)

        if not sections:
            if new_claim:
                entries.add(f"{relative_path}\tS3\t{CHECKPOINT_SMOKE_VIOLATION}")

            continue

        for _heading, evidence, _duplicates in sections:
            if not new_claim:
                continue

            s3_evidence = evidence.get("S3")
            s5_evidence = evidence.get("S5")
            package = path.parent.name
            if not (
                is_bounded_production_checkpoint_smoke(
                    s3_evidence, s5_evidence, package, root
                )
                or is_pre_rule_full_run_checkpoint(
                    s3_evidence, s5_evidence, package, root
                )
            ):
                entries.add(f"{relative_path}\tS3\t{CHECKPOINT_SMOKE_VIOLATION}")

    return entries


def check_training_stage_evidence(root: Path, baseline_path: Path) -> int:
    """Check current training evidence violations against the baseline."""
    current_snapshot = current_entries(root)
    baseline_snapshot = read_entry_baseline(baseline_path)
    unexpected, stale = diff_entry_baseline(current_snapshot, baseline_snapshot)
    checkpoint_gaps = checkpoint_gate_entries(root)
    if not unexpected and not stale and not checkpoint_gaps:
        return 0
    print_entries("New training stage evidence violations:", "+", unexpected)
    print_entries("Stale training stage evidence baseline entries:", "-", stale)
    print_entries(
        "New S5 checkpoint evidence violations:", "+", sorted(checkpoint_gaps)
    )
    return 1


def main(argv: list[str] | None = None) -> int:
    """Run the training stage evidence checker."""
    parser = argparse.ArgumentParser(
        description="Validate machine-readable S0-S5 training evidence rows."
    )
    parser.add_argument("--write-baseline", action="store_true")
    namespace = parser.parse_args(argv)
    should_update_baseline = bool(namespace.write_baseline)
    if should_update_baseline:
        write_entry_baseline(BASELINE_PATH, current_entries(ROOT))
        checkpoint_gaps = checkpoint_gate_entries(ROOT)
        if not checkpoint_gaps:
            return 0

        print_entries(
            "New S5 checkpoint smoke violations:", "+", sorted(checkpoint_gaps)
        )
        return 1
    exit_status = check_training_stage_evidence(ROOT, BASELINE_PATH)
    return exit_status


if __name__ == "__main__":
    raise SystemExit(main())
