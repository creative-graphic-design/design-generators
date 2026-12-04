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
from typing import Literal

import yaml
from yaml.nodes import MappingNode, Node, SequenceNode
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    model_validator,
)
from devharness.baselines import (
    diff_entry_baseline,
    print_entries,
    read_entry_baseline,
    write_entry_baseline,
)
from devharness.markdown import (
    is_table_delimiter,
    iter_heading_sections,
    split_markdown_row,
)

ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = ROOT / "scripts" / "training_stage_evidence_baseline.txt"
CHECKPOINT_GATE_BASELINE_RELATIVE_PATH = (
    Path("scripts") / "training_s5_checkpoint_gate_baseline.txt"
)
CHECKPOINT_GATE_BASELINE_PATHS = frozenset(
    {
        "models/canvas-vae/TRAINING.md",
        "models/cgb-dm/TRAINING.md",
        "models/dlt/TRAINING.md",
        "models/layout-corrector/TRAINING.md",
        "models/layout-diffusion/TRAINING.md",
        "models/layout-dm/TRAINING.md",
        "models/layout-flow/TRAINING.md",
        "models/radm/TRAINING.md",
    }
)
TRAINING_GLOB = "models/*/TRAINING.md"
EVIDENCE_GLOB = "models/*/training-evidence.yaml"
GENERATED_START = "<!-- training-stage-evidence:generated:start -->"
GENERATED_END = "<!-- training-stage-evidence:generated:end -->"
STAGES = ("S0", "S1", "S2", "S3", "S4", "S5")
RALF_INDEX_SCOPE_IDS = frozenset(
    {
        ("cgl", "unconditional"),
        ("cgl", "label"),
        ("cgl", "label-size"),
        ("cgl", "completion"),
        ("cgl", "refinement"),
        ("cgl", "relation"),
        ("pku", "unconditional"),
        ("pku", "label"),
        ("pku", "label-size"),
        ("pku", "completion"),
        ("pku", "refinement"),
        ("pku", "relation"),
    }
)
MISSING_SECTION_STAGE = "*"
PENDING_VALUES = {
    "",
    "-",
    "n/a",
    "na",
    "not recorded",
    "not run",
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
StageName = Literal["S0", "S1", "S2", "S3", "S4", "S5"]
StageStatus = Literal["pending", "in-progress", "complete"]


class CheckpointSmoke(BaseModel):
    """Structured arguments for a bounded production checkpoint run."""

    model_config = ConfigDict(extra="forbid")

    environment: dict[StrictStr, StrictStr]
    argv: list[StrictStr]

    @model_validator(mode="after")
    def validate_environment(self) -> "CheckpointSmoke":
        if any(
            re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) is None
            for key in self.environment
        ):
            raise ValueError(
                "checkpoint smoke environment keys must be shell identifiers"
            )

        return self

    @model_validator(mode="after")
    def validate_argv(self) -> "CheckpointSmoke":
        if not checkpoint_smoke_argv_is_valid(self.argv):
            raise ValueError(
                "checkpoint smoke argv is outside the production allowlist"
            )

        return self


class StageEvidence(BaseModel):
    """Typed evidence for one training stage."""

    model_config = ConfigDict(extra="forbid")

    status: StageStatus
    command: StrictStr
    result: StrictStr
    artifact_paths: list[StrictStr] = Field(default_factory=list)
    checkpoint_smoke: CheckpointSmoke | None = None
    checkpoint_path: StrictStr | None = None
    checkpoint_sha256: StrictStr | None = None
    manifest: StrictStr | None = None
    evaluation_path_parity: StrictStr | None = None

    @model_validator(mode="after")
    def validate_paths(self) -> "StageEvidence":
        paths = [*self.artifact_paths]
        paths.extend(
            path
            for path in (
                self.checkpoint_path,
                self.manifest,
                self.evaluation_path_parity,
            )
            if path is not None
        )
        if any(not is_typed_artifact_path(path) for path in paths):
            raise ValueError("stage evidence contains an invalid artifact path")

        if self.status == "complete":
            if is_pending_or_placeholder(self.command) or is_pending_or_placeholder(
                self.result
            ):
                raise ValueError(
                    "complete stage evidence must include command and result"
                )

            if not self.artifact_paths and not (
                self.manifest is not None and self.evaluation_path_parity is not None
            ):
                raise ValueError("complete stage evidence must include artifact paths")

        if (self.checkpoint_path is None) != (self.checkpoint_sha256 is None):
            raise ValueError("checkpoint path and SHA-256 must be provided together")

        if self.checkpoint_path is not None and not self.checkpoint_path.endswith(
            ".ckpt"
        ):
            raise ValueError("checkpoint path must name a .ckpt file")

        if (
            self.checkpoint_sha256 is not None
            and re.fullmatch(r"[0-9a-fA-F]{64}", self.checkpoint_sha256) is None
        ):
            raise ValueError("checkpoint SHA-256 must contain 64 hexadecimal digits")

        if self.manifest is not None and (
            not self.manifest.startswith(ARTIFACT_PREFIXES)
            or Path(self.manifest).name != "manifest.json"
        ):
            raise ValueError("S5 manifest must be a repository-relative manifest.json")

        if self.evaluation_path_parity == self.manifest and self.manifest is not None:
            raise ValueError("manifest and evaluation-path parity paths must differ")

        return self


class EvidenceScope(BaseModel):
    """Evidence for one dataset and optional condition."""

    model_config = ConfigDict(extra="forbid")

    dataset: StrictStr = Field(min_length=1)
    condition: StrictStr | None = Field(default=None, min_length=1)
    training_seeds: list[StrictInt] = Field(default_factory=list)
    full_run_config: StrictStr | None = None
    source_commit: StrictStr | None = None
    stages: dict[StageName, StageEvidence]

    @model_validator(mode="after")
    def validate_scope(self) -> "EvidenceScope":
        if len(set(self.training_seeds)) != len(self.training_seeds):
            raise ValueError("training seeds must be unique within a scope")

        s5 = self.stages.get("S5")
        if not self.training_seeds and (s5 is None or s5.status == "in-progress"):
            raise ValueError("empty training seeds are valid only for pending work")

        if (
            self.source_commit is not None
            and re.fullmatch(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})", self.source_commit)
            is None
        ):
            raise ValueError("source commit must be a 40- or 64-digit hexadecimal hash")

        for stage, evidence in self.stages.items():
            if stage != "S3" and any(
                value is not None
                for value in (
                    evidence.checkpoint_smoke,
                    evidence.checkpoint_path,
                    evidence.checkpoint_sha256,
                )
            ):
                raise ValueError("checkpoint-smoke fields are valid only for S3")

            if stage != "S5" and any(
                value is not None
                for value in (evidence.manifest, evidence.evaluation_path_parity)
            ):
                raise ValueError("manifest fields are valid only for S5")

        s3 = self.stages.get("S3")
        if (
            s3 is not None
            and s3.checkpoint_smoke is not None
            and self.full_run_config is not None
            and not checkpoint_smoke_argv_is_valid(
                s3.checkpoint_smoke.argv, self.full_run_config
            )
        ):
            raise ValueError("checkpoint smoke config must match full_run_config")

        if s5 is not None and s5.status == "complete":
            incomplete_stages = [
                stage
                for stage in ("S0", "S1", "S2", "S3", "S4")
                if self.stages.get(stage) is None
                or self.stages[stage].status != "complete"
            ]
            if incomplete_stages:
                stage_names = ", ".join(incomplete_stages)
                raise ValueError(
                    "complete S5 evidence requires complete S0-S4 stages; "
                    f"missing or incomplete: {stage_names}"
                )

            if not self.training_seeds:
                raise ValueError(
                    "complete S5 evidence requires recorded training seeds"
                )

            if (
                self.full_run_config is None
                or s5.manifest is None
                or s5.evaluation_path_parity is None
            ):
                raise ValueError(
                    "complete S5 evidence requires config and parity artifacts"
                )

        return self


class TrainingEvidence(BaseModel):
    """Typed YAML evidence for one model package."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    package: StrictStr = Field(min_length=1)
    scopes: list[EvidenceScope] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_scopes(self) -> "TrainingEvidence":
        scope_ids = [(scope.dataset, scope.condition) for scope in self.scopes]
        if len(set(scope_ids)) != len(scope_ids):
            raise ValueError("training evidence scopes must be unique")

        if any(set(scope.stages) != set(STAGES) for scope in self.scopes):
            raise ValueError("every training evidence scope must define S0-S5")

        return self


@dataclass(frozen=True)
class MarkdownStageEvidence:
    """One machine-readable training stage evidence row."""

    stage: str
    command: str
    artifact: str
    result: str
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
    return re.sub(r"[^a-z0-9]+", "", value.strip().strip("`").lower())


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

    seed_loop = re.fullmatch(r"for SEED in 0 1 2; do (.+); done", command)
    if seed_loop is not None:
        body = seed_loop.group(1)
        if (
            command.count(";") != 2
            or any(
                operator in body
                for operator in ("&&", "||", ";", "|", ">", "<", "&", "`", "$(")
            )
            or re.search(r"\btraingen\s+fit\b", body) is None
            or re.search(
                r"""(?:^|\s)--seed_everything=(?:"\$\{SEED\}"|'\$\{SEED\}'|\$\{SEED\})(?=\s|$)""",
                body,
            )
            is None
        ):
            return False

        return is_rerunnable_command(body)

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
    if normalized in PENDING_VALUES or " " in artifact:
        return False
    if ".." in Path(artifact).parts or artifact.endswith("/TRAINING.md"):
        return False
    return artifact.startswith(ARTIFACT_PREFIXES) or artifact.startswith(
        GITHUB_ARTIFACT_PREFIX
    )


def is_typed_artifact_path(value: str) -> bool:
    """Return whether one YAML artifact is a portable path or project URL."""
    return (
        ";" not in value
        and "`" not in value
        and "\\" not in value
        and is_artifact_path(value)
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
        and manifest.startswith(ARTIFACT_PREFIXES)
        and Path(manifest).name == "manifest.json"
        and is_artifact_path(parity_path)
        and parity_path != manifest
    )


def load_training_evidence(path: Path, root: Path = ROOT) -> TrainingEvidence:
    """Load and validate one package's safe YAML evidence record."""
    source_text = path.read_text(encoding="utf-8")
    try:
        document = yaml.compose(source_text, Loader=yaml.SafeLoader)
        loaded_evidence = yaml.safe_load(source_text)
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: invalid YAML: {error}") from error

    validate_unique_yaml_keys(document)
    evidence = TrainingEvidence.model_validate(loaded_evidence)

    for scope in evidence.scopes:
        if scope.full_run_config is None:
            continue

        config_path = Path(scope.full_run_config)
        if (
            config_path.is_absolute()
            or ".." in config_path.parts
            or "\\" in scope.full_run_config
            or config_path.parts[:2] != ("models", evidence.package)
            or config_path.suffix not in {".yaml", ".yml"}
            or "training" not in config_path.parts
            or not (root / config_path).is_file()
            or not is_tracked_file(root, config_path)
        ):
            raise ValueError(
                f"{path}: full_run_config must be a tracked package training config"
            )

    return evidence


def evidence_tables(evidence: TrainingEvidence) -> list[str]:
    """Render the generated tables for one package evidence file."""
    tables = [render_stage_evidence_table(scope) for scope in evidence.scopes]
    scope_ids = {(scope.dataset, scope.condition) for scope in evidence.scopes}
    if evidence.package == "ralf" and scope_ids == RALF_INDEX_SCOPE_IDS:
        tables.insert(0, render_evidence_index(evidence))

    return tables


def render_stage_evidence_table(scope: EvidenceScope) -> str:
    """Render one dataset and condition as a Stage Evidence Markdown table."""
    headers = (
        "Stage",
        "Status",
        "Command",
        "Checkpoint Smoke Command",
        "Full-run Config",
        "Artifact",
        "Result",
        "Checkpoint Path",
        "Checkpoint SHA-256",
    )
    rows = []
    for stage_name in STAGES:
        stage = scope.stages.get(stage_name)
        if stage is None:
            continue

        smoke = "not required"
        if stage.checkpoint_smoke is not None:
            smoke = " ".join(
                f"{key}={_shell_quote_environment_value(value)}"
                for key, value in stage.checkpoint_smoke.environment.items()
            )
            argv = shlex.join(stage.checkpoint_smoke.argv)
            smoke = f"{smoke} {argv}".strip()

        if stage_name == "S5":
            artifact_parts = []
            if stage.manifest is not None:
                artifact_parts.append(_markdown_cell(stage.manifest, code=True))

            if stage.evaluation_path_parity is not None:
                artifact_parts.append(
                    "evaluation-path-parity: "
                    + _markdown_cell(stage.evaluation_path_parity, code=True)
                )

            artifact_parts.extend(
                _markdown_cell(path, code=True) for path in stage.artifact_paths
            )
        else:
            artifact_parts = [
                _markdown_cell(path, code=True) for path in stage.artifact_paths
            ]

        artifact = "; ".join(artifact_parts) if artifact_parts else "pending"
        rows.append(
            (
                stage_name,
                stage.status,
                _markdown_cell(stage.command, code=True),
                _markdown_cell(smoke, code=True),
                _markdown_cell(
                    scope.full_run_config
                    if stage_name == "S5" and scope.full_run_config is not None
                    else "not required",
                    code=True,
                ),
                artifact,
                _markdown_cell(stage.result),
                _markdown_cell(stage.checkpoint_path or "not required", code=True),
                _markdown_cell(stage.checkpoint_sha256 or "not required", code=True),
            )
        )

    return _markdown_table(headers, rows)


def _shell_quote_environment_value(value: str) -> str:
    """Quote an assignment value without hiding its assignment prefix."""
    if "$" not in value:
        return shlex.quote(value)

    escaped = []
    index = 0
    while index < len(value):
        character = value[index]
        if character == "$":
            variable = None
            if index == 0 or value[index - 1] != "$":
                variable = re.match(
                    r"\$(?:[A-Za-z_][A-Za-z0-9_]*|\{[A-Za-z_][A-Za-z0-9_]*\})",
                    value[index:],
                )

            if variable is not None:
                escaped.append(variable.group())
                index += len(variable.group())
                continue

            escaped.append("\\$")
        elif character == "\\":
            escaped.append("\\\\")
        elif character in {'"', "`"}:
            escaped.append(f"\\{character}")
        else:
            escaped.append(character)

        index += 1

    return f'"{"".join(escaped)}"'


def render_evidence_index(evidence: TrainingEvidence) -> str:
    """Render the RALF condition status and S5 artifact index."""
    headers = (
        "Dataset",
        "Condition",
        "S5 Status",
        "Training Seeds",
        "Manifest",
        "Evaluation-Path Parity",
    )
    rows = []
    for scope in evidence.scopes:
        s5 = scope.stages.get("S5")
        rows.append(
            (
                scope.dataset,
                scope.condition or "default",
                s5.status if s5 is not None else "pending",
                ", ".join(str(seed) for seed in scope.training_seeds) or "pending",
                _markdown_cell(
                    s5.manifest if s5 and s5.manifest else "pending", code=True
                ),
                _markdown_cell(
                    s5.evaluation_path_parity
                    if s5 and s5.evaluation_path_parity
                    else "pending",
                    code=True,
                ),
            )
        )

    return _markdown_table(headers, rows)


def _markdown_cell(value: str, code: bool = False) -> str:
    """Escape table separators and flatten a YAML value for Markdown."""
    flattened = " ".join(value.split())
    escaped = flattened.replace("|", r"\|")
    is_placeholder = (
        is_pending_or_placeholder(flattened) or flattened.lower() == "not required"
    )
    if not code or is_placeholder:
        return escaped

    delimiter = "`" * (
        max((len(run) for run in re.findall(r"`+", flattened)), default=0) + 1
    )
    padding = " " if flattened.startswith("`") or flattened.endswith("`") else ""
    return f"{delimiter}{padding}{escaped}{padding}{delimiter}"


def _markdown_table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    """Render aligned Markdown rows with escaped cell contents."""
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def format_row(cells: tuple[str, ...]) -> str:
        return (
            "| "
            + " | ".join(cell.ljust(widths[index]) for index, cell in enumerate(cells))
            + " |"
        )

    divider = tuple("-" * width for width in widths)
    return "\n".join(
        (format_row(headers), format_row(divider), *(format_row(row) for row in rows))
    )


def generated_regions(text: str) -> tuple[list[str], str, list[str]]:
    """Return generated table bodies, prose without them, and marker errors."""
    regions: list[str] = []
    prose: list[str] = []
    body: list[str] | None = None
    errors: list[str] = []
    for line in text.splitlines():
        if line.strip() == GENERATED_START:
            if body is not None:
                errors.append("generated Stage Evidence markers are nested")
            else:
                body = []

            continue
        if line.strip() == GENERATED_END:
            if body is None:
                errors.append("generated Stage Evidence end marker has no start")
            else:
                regions.append("\n".join(body))
                body = None

            continue
        if body is None:
            prose.append(line)
        else:
            body.append(line)

    if body is not None:
        errors.append("generated Stage Evidence start marker has no end")

    return regions, "\n".join(prose), errors


def replace_generated_regions(text: str, tables: list[str]) -> str:
    """Replace existing generated regions in order, preserving authored text."""
    regions, _prose, errors = generated_regions(text)
    if errors or len(regions) != len(tables):
        raise ValueError("generated marker count does not match YAML records")

    lines = text.splitlines()
    output: list[str] = []
    replacement_index = 0
    inside = False
    for line in lines:
        if line.strip() == GENERATED_START:
            output.extend((line, tables[replacement_index]))
            replacement_index += 1
            inside = True
            continue

        if line.strip() == GENERATED_END:
            output.append(line)
            inside = False
            continue

        if not inside:
            output.append(line)

    return "\n".join(output) + ("\n" if text.endswith("\n") else "")


def validate_unique_yaml_keys(document: Node | None) -> None:
    """Reject duplicate YAML mapping keys before safe loading overwrites them."""
    visited: set[int] = set()

    def visit(node: Node) -> None:
        if id(node) in visited:
            return

        visited.add(id(node))
        if isinstance(node, MappingNode):
            seen: set[tuple[str, str]] = set()
            for key_node, value_node in node.value:
                key = (key_node.tag, getattr(key_node, "value", ""))
                if key in seen:
                    raise ValueError(f"duplicate YAML mapping key: {key[1]}")

                seen.add(key)
                visit(key_node)
                visit(value_node)

            return

        if isinstance(node, SequenceNode):
            for item in node.value:
                visit(item)

    if document is not None:
        visit(document)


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


def s5_yaml_record_signature(path: Path, text: str, root: Path = ROOT) -> str:
    """Fingerprint normalized YAML S5 records and claims outside generated tables."""
    evidence_path = path.parent / "training-evidence.yaml"
    evidence = load_training_evidence(evidence_path, root)
    s5_records = [
        {
            "dataset": scope.dataset,
            "condition": scope.condition,
            "training_seeds": scope.training_seeds,
            "full_run_config": scope.full_run_config,
            "source_commit": scope.source_commit,
            "stage": scope.stages["S5"].model_dump(mode="json"),
        }
        for scope in sorted(
            evidence.scopes,
            key=lambda item: (item.dataset, item.condition or ""),
        )
    ]

    _regions, prose, _marker_errors = generated_regions(text)
    payload = json.dumps(
        {"claim_clauses": s5_claim_clauses(prose), "s5_records": s5_records},
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_checkpoint_gate_baseline_paths(baseline_path: Path) -> None:
    """Require the checkpoint baseline to retain its approved document paths."""
    entries = [
        line
        for line in baseline_path.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    paths = [entry.partition("\t")[0] for entry in entries]
    if (
        len(paths) != len(CHECKPOINT_GATE_BASELINE_PATHS)
        or len(set(paths)) != len(paths)
        or set(paths) != CHECKPOINT_GATE_BASELINE_PATHS
    ):
        raise ValueError(
            "checkpoint-gate baseline must contain exactly the approved paths"
        )


def refresh_checkpoint_baseline_entry(root: Path, relative_path: str) -> None:
    """Replace the YAML fingerprint for exactly one existing baseline entry."""
    baseline_path = root / CHECKPOINT_GATE_BASELINE_RELATIVE_PATH
    training_path = root / relative_path
    if (
        Path(relative_path).is_absolute()
        or ".." in Path(relative_path).parts
        or "\\" in relative_path
        or training_path.relative_to(root).as_posix() != relative_path
        or not training_path.is_file()
        or training_path.name != "TRAINING.md"
        or training_path.parent.parent != root / "models"
    ):
        raise ValueError("path must name an existing models/<package>/TRAINING.md")

    evidence_path = training_path.parent / "training-evidence.yaml"
    if not evidence_path.is_file():
        raise ValueError("YAML training evidence is required to refresh an entry")

    if not baseline_path.is_file():
        raise ValueError("checkpoint-gate baseline does not exist")

    lines = baseline_path.read_text(encoding="utf-8").splitlines(keepends=True)
    matching_indexes = [
        index
        for index, line in enumerate(lines)
        if line.split("\t", maxsplit=1)[0] == relative_path and not line.startswith("#")
    ]
    if len(matching_indexes) != 1:
        raise ValueError("path must match exactly one existing baseline entry")

    text = training_path.read_text(encoding="utf-8")
    signature = s5_yaml_record_signature(training_path, text, root)
    index = matching_indexes[0]
    line = lines[index]
    newline = "\r\n" if line.endswith("\r\n") else "\n" if line.endswith("\n") else ""
    lines[index] = f"{relative_path}\t{signature}{newline}"
    baseline_path.write_text("".join(lines), encoding="utf-8")


def _parse_stage_evidence_lines(
    lines: list[str],
) -> list[tuple[dict[str, MarkdownStageEvidence], set[str]]]:
    """Parse every machine-readable Stage Evidence table in a section."""
    required_headers = {"stage", "command", "artifact", "result"}
    tables = []

    index = 0
    while index < len(lines):
        line = lines[index]
        if not line.lstrip().startswith("|"):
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
                "checkpointsmokecommand",
                "fullrunconfig",
                "checkpointpath",
                "checkpointsha256",
            )
        }
        evidence: dict[str, MarkdownStageEvidence] = {}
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

            evidence[stage] = MarkdownStageEvidence(
                stage=stage,
                command=cells[positions["command"]],
                artifact=cells[positions["artifact"]],
                result=cells[positions["result"]],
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
) -> list[tuple[str, dict[str, MarkdownStageEvidence], set[str]]]:
    """Parse only explicitly marked generated Stage Evidence tables."""
    sections = []
    regions, _prose, _errors = generated_regions(text)
    for index, region in enumerate(regions):
        for evidence, duplicates in _parse_stage_evidence_lines(region.splitlines()):
            sections.append((f"generated region {index + 1}", evidence, duplicates))

    return sections


def parse_legacy_stage_evidence_sections(
    text: str,
) -> list[tuple[str, dict[str, MarkdownStageEvidence], set[str]]]:
    """Parse authored tables while a package has not migrated to YAML."""
    sections = []
    for heading, lines in iter_heading_sections(text):
        if heading.lower() != "stage evidence":
            continue
        for evidence, duplicates in _parse_stage_evidence_lines(lines):
            sections.append((heading, evidence, duplicates))

    return sections


def parse_stage_evidence(
    text: str,
) -> tuple[dict[str, MarkdownStageEvidence], set[str]]:
    """Parse the first machine-readable Stage Evidence table."""
    for _heading, evidence, duplicates in parse_stage_evidence_sections(text):
        return evidence, duplicates
    return {}, set()


def training_docs(root: Path) -> list[Path]:
    """Return training reproduction documents covered by this check."""
    return sorted(path for path in root.glob(TRAINING_GLOB) if path.is_file())


def violations_for_training_doc(path: Path, root: Path) -> list[StageEvidenceViolation]:
    """Return evidence violations for one TRAINING.md.

    S5 artifact diagnostics run before row-completeness diagnostics without
    suppressing a completeness diagnostic for an otherwise valid S5 artifact.
    """
    text = path.read_text(encoding="utf-8")
    relative_path = path.relative_to(root).as_posix()
    violations: list[StageEvidenceViolation] = []
    regions, prose, marker_errors = generated_regions(text)
    evidence_path = path.parent / "training-evidence.yaml"
    typed_scopes: list[EvidenceScope] | None = None
    if evidence_path.is_file():
        try:
            evidence = load_training_evidence(evidence_path, root)
        except (OSError, ValueError) as error:
            return [
                StageEvidenceViolation(
                    relative_path,
                    MISSING_SECTION_STAGE,
                    f"invalid training evidence YAML: {error}",
                )
            ]
        typed_scopes = evidence.scopes

        if evidence.package != path.parent.name:
            marker_errors.append("YAML package does not match its model directory")

        expected_tables = evidence_tables(evidence)
        if marker_errors or len(regions) != len(expected_tables):
            marker_errors.append(
                "generated Stage Evidence regions do not match YAML records"
            )
        elif any(
            actual.strip() != expected.strip()
            for actual, expected in zip(regions, expected_tables)
        ):
            marker_errors.append(
                "generated Stage Evidence table is out of sync with YAML"
            )

        if marker_errors:
            violations.append(
                StageEvidenceViolation(
                    relative_path,
                    MISSING_SECTION_STAGE,
                    "; ".join(sorted(set(marker_errors))),
                )
            )

        evidence_sections = parse_stage_evidence_sections(text)
        if marker_errors or len(evidence_sections) != len(typed_scopes):
            typed_scopes = None
    else:
        if regions or marker_errors:
            violations.append(
                StageEvidenceViolation(
                    relative_path,
                    MISSING_SECTION_STAGE,
                    "generated Stage Evidence regions require training-evidence.yaml",
                )
            )
        evidence_sections = parse_legacy_stage_evidence_sections(text)

    if not has_s5_claim(prose):
        return violations

    if not has_reproduction_results_heading(prose):
        violations.append(
            StageEvidenceViolation(
                relative_path,
                MISSING_SECTION_STAGE,
                "S5 result claim requires a Reproduction Results heading",
            )
        )

    if not evidence_sections:
        violations.append(
            StageEvidenceViolation(
                relative_path,
                MISSING_SECTION_STAGE,
                "S5 result claim requires a Stage Evidence table",
            )
        )

        return violations

    if typed_scopes is not None:
        s5_records = [scope.stages.get("S5") for scope in typed_scopes]
        if s5_records and all(
            record is not None and record.status == "pending" for record in s5_records
        ):
            violations.append(
                StageEvidenceViolation(
                    relative_path,
                    "S5",
                    "completed S5 claim conflicts with pending evidence",
                )
            )

    for scope_index, (_heading, evidence, duplicates) in enumerate(evidence_sections):
        scope_s5 = (
            typed_scopes[scope_index].stages.get("S5")
            if typed_scopes is not None
            else None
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
            row = evidence.get(stage)
            if row is None:
                violations.append(
                    StageEvidenceViolation(
                        relative_path,
                        stage,
                        "S5 result claim requires a complete evidence row for this stage",
                    )
                )
            elif (
                stage == "S5" and scope_s5 is not None and scope_s5.status == "pending"
            ):
                continue
            elif stage == "S5" and not is_pending_or_placeholder(row.artifact):
                manifest, parity_path = parse_s5_artifact_paths(row.artifact)
                if parity_path is None:
                    violations.append(
                        StageEvidenceViolation(
                            relative_path,
                            stage,
                            "S5 artifact must include an evaluation-path parity artifact reference",
                        )
                    )
                elif not s5_artifact_paths_are_valid(manifest, parity_path):
                    violations.append(
                        StageEvidenceViolation(
                            relative_path,
                            stage,
                            "S5 artifact must cite a repository- or cache-relative manifest.json and evaluation-path parity artifact",
                        )
                    )
                elif not row.is_complete:
                    violations.append(
                        StageEvidenceViolation(
                            relative_path,
                            stage,
                            "stage evidence row has a placeholder command, artifact, or result",
                        )
                    )
            elif not row.is_complete:
                violations.append(
                    StageEvidenceViolation(
                        relative_path,
                        stage,
                        "stage evidence row has a placeholder command, artifact, or result",
                    )
                )

    return violations


def current_entries(root: Path) -> set[str]:
    """Return current violation entries."""
    entries: set[str] = set()
    for path in training_docs(root):
        violations = violations_for_training_doc(path, root)
        entries.update(violation.as_baseline_entry() for violation in violations)

    for evidence_path in root.glob(EVIDENCE_GLOB):
        if not (evidence_path.parent / "TRAINING.md").is_file():
            relative_path = evidence_path.relative_to(root).as_posix()
            entries.add(
                f"{relative_path}\t{MISSING_SECTION_STAGE}\ttraining evidence has no TRAINING.md"
            )
            try:
                load_training_evidence(evidence_path, root)
            except (OSError, ValueError) as error:
                entries.add(
                    f"{relative_path}\t{MISSING_SECTION_STAGE}\tinvalid training evidence YAML: {error}"
                )

    return entries


def is_bounded_production_checkpoint_smoke(
    evidence: MarkdownStageEvidence | None,
    full_run_evidence: MarkdownStageEvidence | None,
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

    return checkpoint_smoke_argv_is_valid(
        tokens, unquote_cell(full_run_evidence.full_run_config)
    )


def checkpoint_smoke_argv_is_valid(
    tokens: list[str], expected_config: str | None = None
) -> bool:
    """Validate structured checkpoint-smoke argv against the production allowlist."""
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

    if expected_config is not None and config_values[0] != expected_config:
        return False

    return True


def checkpoint_record_matches_full_run_config(
    evidence: MarkdownStageEvidence | None,
    full_run_evidence: MarkdownStageEvidence | None,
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
    evidence: MarkdownStageEvidence | None,
    full_run_evidence: MarkdownStageEvidence | None,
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
    evidence: MarkdownStageEvidence,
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
    if root == ROOT:
        validate_checkpoint_gate_baseline_paths(baseline_path)

    grandfathered = (
        read_entry_baseline(baseline_path) if baseline_path.is_file() else set()
    )
    entries: set[str] = set()

    for path in training_docs(root):
        text = path.read_text(encoding="utf-8")
        relative_path = path.relative_to(root).as_posix()
        claimed = has_s5_claim(text)
        evidence_path = path.parent / "training-evidence.yaml"
        typed_evidence = None
        baseline_signatures = {
            signature
            for entry in grandfathered
            if entry.startswith(f"{relative_path}\t")
            and (signature := entry.partition("\t")[2])
        }
        migrated_signature = None
        if evidence_path.is_file():
            try:
                typed_evidence = load_training_evidence(evidence_path, root)
                migrated_signature = s5_yaml_record_signature(path, text, root)
            except (OSError, ValueError, yaml.YAMLError):
                pass

        grandfathered_claim = claimed and migrated_signature in baseline_signatures
        if evidence_path.is_file() and typed_evidence is None:
            continue

        if typed_evidence is not None:
            if migrated_signature in baseline_signatures:
                continue

            regions, _prose, marker_errors = generated_regions(text)
            expected_tables = evidence_tables(typed_evidence)
            if marker_errors or len(regions) != len(expected_tables):
                continue

            sections = parse_stage_evidence_sections(text)
            if len(sections) != len(typed_evidence.scopes):
                continue

            for scope, (_heading, evidence, _duplicates) in zip(
                typed_evidence.scopes, sections
            ):
                s5_scope = scope.stages.get("S5")
                if s5_scope is None or s5_scope.status != "complete":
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

            continue

        new_claim = claimed and not grandfathered_claim
        sections = parse_legacy_stage_evidence_sections(text)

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
    parser.add_argument("--refresh-checkpoint-baseline", metavar="TRAINING_MD")
    namespace = parser.parse_args(argv)
    if namespace.refresh_checkpoint_baseline is not None:
        if namespace.write_baseline:
            parser.error(
                "--refresh-checkpoint-baseline cannot be combined with --write-baseline"
            )

        try:
            refresh_checkpoint_baseline_entry(
                ROOT, namespace.refresh_checkpoint_baseline
            )
        except (OSError, ValueError, yaml.YAMLError) as error:
            parser.error(str(error))

        return 0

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
