from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import ModuleType

import pytest

from devharness import baselines


def load_check_training_stage_evidence() -> ModuleType:
    module_path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "check_training_stage_evidence.py"
    )
    spec = importlib.util.spec_from_file_location(
        "check_training_stage_evidence", module_path
    )
    assert spec is not None
    assert isinstance(spec.loader, SourceFileLoader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


check_training_stage_evidence = load_check_training_stage_evidence()


def write_training_md(root: Path, package: str, text: str) -> Path:
    path = root / "models" / package / "TRAINING.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = text.replace("--package pkg", f"--package {package}")
    text = text.replace("models/pkg/", f"models/{package}/")
    path.write_text(text, encoding="utf-8")
    config_path = root / "models" / package / "configs" / "training" / "full.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        "trainer:\n"
        "  callbacks:\n"
        "    - class_path: lightning.pytorch.callbacks.ModelCheckpoint\n"
        "      init_args:\n"
        "        monitor: val_loss\n"
        "        save_top_k: 1\n"
        "        filename: best\n",
        encoding="utf-8",
    )
    if not (root / ".git").exists():
        subprocess.run(["git", "init", "--quiet", str(root)], check=True)
    subprocess.run(
        ["git", "-C", str(root), "add", "--", config_path.relative_to(root).as_posix()],
        check=True,
    )
    return path


def complete_stage_evidence_table(checkpoint_fields: bool = True) -> str:
    checkpoint_headers = (
        " | Checkpoint Path | Checkpoint SHA-256 |" if checkpoint_fields else ""
    )
    checkpoint_values = (
        " | `.cache/pkg/s3/checkpoints/best.ckpt` | "
        "`aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa` |"
        if checkpoint_fields
        else ""
    )
    return f"""
## Stage Evidence

| Stage | Command | Status | Checkpoint Smoke Command | Full-run Config | Artifact | Result{checkpoint_headers}
| --- | --- | --- | --- | --- | --- | ---{(" | --- | --- |" if checkpoint_fields else "")}
| S0 | `uv run pytest s0` | complete | not required | not required | `.cache/pkg/s0.json` | Static config parity passed.{(" | — | — |" if checkpoint_fields else "")}
| S1 | `uv run pytest s1` | complete | not required | not required | `.cache/pkg/s1.json` | Fixed-batch trace parity passed.{(" | — | — |" if checkpoint_fields else "")}
| S2 | `uv run pytest s2` | complete | not required | not required | `.cache/pkg/s2.json` | One optimizer step parity passed.{(" | — | — |" if checkpoint_fields else "")}
| S3 | `uv run pytest s3-trajectory` | complete | `uv run --package pkg --extra training traingen fit --config models/pkg/configs/training/full.yaml --trainer.max_epochs=1 --trainer.limit_train_batches=2 --trainer.limit_val_batches=2` | not required | `.cache/pkg/s3/metrics.csv` | Multi-batch deterministic run passed.{checkpoint_values}
| S4 | `uv run pytest s4` | complete | not required | not required | `.cache/pkg/s4/stream.jsonl` | Loader stream parity passed.{(" | — | — |" if checkpoint_fields else "")}
| S5 | `uv run train full` | complete | not required | `models/pkg/configs/training/full.yaml` | `.cache/pkg/full-run/manifest.json; evaluation-path-parity: .cache/pkg/full-run/evaluation-path-parity.json` | training-seed n=3 accepted.{(" | — | — |" if checkpoint_fields else "")}
"""


def stage_evidence_table_with_s5_changes(
    *, status: str, artifact: str, result: str
) -> str:
    lines = complete_stage_evidence_table().splitlines()
    headers: dict[str, int] = {}
    for index, line in enumerate(lines):
        if not line.lstrip().startswith("|"):
            continue
        cells = check_training_stage_evidence.split_markdown_row(line)
        if "stage" in {
            check_training_stage_evidence.normalize_header(cell) for cell in cells
        }:
            headers = {
                check_training_stage_evidence.normalize_header(cell): position
                for position, cell in enumerate(cells)
            }
            continue
        if not cells or cells[headers.get("stage", 0)].upper() != "S5":
            continue

        cells[headers["status"]] = status
        cells[headers["artifact"]] = artifact
        cells[headers["result"]] = result
        lines[index] = "| " + " | ".join(cells) + " |"
        break

    return "\n".join(lines)


def write_full_run_checkpoint_evidence(
    root: Path,
    package: str,
    launched_at: str,
    checkpoint_path: str = ".cache/pkg/full-run/checkpoints/best.ckpt",
    config_text: str | None = None,
) -> Path:
    table = complete_stage_evidence_table()
    table = table.replace(
        "uv run --package pkg --extra training traingen fit --config "
        "models/pkg/configs/training/full.yaml --trainer.max_epochs=1 "
        "--trainer.limit_train_batches=2 --trainer.limit_val_batches=2",
        "not required",
    )
    table = table.replace(".cache/pkg/s3/checkpoints/best.ckpt", checkpoint_path)
    table = table.replace(
        "Multi-batch deterministic run passed.",
        f"Full-run top-k checkpoint saved training step=12; "
        f"manifest launched_at={launched_at}",
    )
    table = table.replace(
        "training-seed n=3 accepted.",
        f"manifest launched_at={launched_at}; training-seed n=3 accepted.",
    )
    path = write_training_md(
        root,
        package,
        f"# Training\n\n## Reproduction Results\n\n"
        f"Package training reproduction is achieved with training-seed n=3.\n"
        f"{table}",
    )
    if config_text is not None:
        config_path = root / "models" / package / "configs" / "training" / "full.yaml"
        config_path.write_text(config_text, encoding="utf-8")
        subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "add",
                "--",
                config_path.relative_to(root).as_posix(),
            ],
            check=True,
        )

    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=Training evidence test",
            "-c",
            "user.email=training-evidence@example.com",
            "commit",
            "--quiet",
            "-m",
            "full-run config",
        ],
        check=True,
    )
    source_commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    training_md = root / "models" / package / "TRAINING.md"
    training_md.write_text(
        training_md.read_text(encoding="utf-8").replace(
            f"manifest launched_at={launched_at}; training-seed",
            f"manifest launched_at={launched_at}; "
            f"source_commit={source_commit}; training-seed",
        ),
        encoding="utf-8",
    )
    manifest = root / ".cache" / "pkg" / "full-run" / "manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps(
            {
                "config": f"models/{package}/configs/training/full.yaml",
                "source_commit": source_commit,
                "launched_at": launched_at,
                "artifacts": {checkpoint_path: "a" * 64},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def test_parse_stage_evidence_accepts_complete_rows() -> None:
    evidence = check_training_stage_evidence.parse_stage_evidence(
        complete_stage_evidence_table()
    )

    rows, duplicates = evidence
    assert sorted(rows) == ["S0", "S1", "S2", "S3", "S4", "S5"]
    assert rows["S0"].is_complete
    assert duplicates == set()


def test_s5_claim_checks_multiple_exact_stage_evidence_sections(tmp_path: Path) -> None:
    second_table = complete_stage_evidence_table().replace(
        "Loader stream parity passed.", "TODO"
    )
    write_training_md(
        tmp_path,
        "layout-dm",
        f"""
# Training

## Reproduction Results

Package training reproduction is achieved with training-seed n=3.

{complete_stage_evidence_table()}
{second_table}
""",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS4\tstage evidence row has a placeholder command, artifact, or result"
    }


def test_s5_claim_checks_multiple_tables_under_one_stage_evidence_heading(
    tmp_path: Path,
) -> None:
    second_table = (
        complete_stage_evidence_table()
        .replace("## Stage Evidence\n\n", "")
        .replace("Multi-batch deterministic run passed.", "TODO")
    )
    write_training_md(
        tmp_path,
        "layout-dm",
        f"""
# Training

## Reproduction Results

Package training reproduction is achieved with training-seed n=3.

## Stage Evidence

{complete_stage_evidence_table()}

Additional condition evidence follows.

{second_table}
""",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS3\tstage evidence row has a placeholder command, artifact, or result"
    }


def test_condition_named_stage_evidence_heading_is_parsed(tmp_path: Path) -> None:
    write_training_md(
        tmp_path,
        "layout-dm",
        f"""
# Training

## Reproduction Results

Package training reproduction is achieved with training-seed n=3.

## PKU relation Stage Evidence

{complete_stage_evidence_table().replace("## Stage Evidence", "")}
""",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == set()


def test_other_heading_does_not_define_a_stage_evidence_table(
    tmp_path: Path,
) -> None:
    write_training_md(
        tmp_path,
        "layout-dm",
        "## Reproduction Results\n\n"
        "Package training reproduction is achieved with training-seed n=3.\n\n"
        "## PKU relation records\n\n"
        + complete_stage_evidence_table().replace("## Stage Evidence", ""),
    )

    expected = (
        "models/layout-dm/TRAINING.md\t*\tS5 result claim requires a Stage Evidence table: "
        "## Reproduction Results Package training reproduction is achieved with training-seed n=3 "
        "| ## Reproduction Results Package training reproduction is achieved with training-seed n=3. "
        'For unfinished work write "S5 is pending." or "S5 is not claimed.".'
    )
    assert check_training_stage_evidence.current_entries(tmp_path) == {expected}


def test_stage_evidence_accepts_assignment_prefixed_commands() -> None:
    assert check_training_stage_evidence.is_rerunnable_command(
        'CUDA_VISIBLE_DEVICES="" PARITY_REQUIRE=1 uv run pytest models/pkg/tests'
    )
    assert check_training_stage_evidence.is_rerunnable_command(
        "CACHE_DIR= python models/pkg/scripts/check.py"
    )
    assert check_training_stage_evidence.is_rerunnable_command(
        'CUDA_VISIBLE_DEVICES=<gpu-index> "$PACKAGE_VENV/bin/python" check.py'
    )
    assert not check_training_stage_evidence.is_rerunnable_command(
        '"/opt/conda/bin/python" check.py'
    )
    assert not check_training_stage_evidence.is_rerunnable_command(
        '"./.venv/bin/python" check.py'
    )
    assert not check_training_stage_evidence.is_rerunnable_command(
        '"$PACKAGE_VENV/bin/bash" check.py'
    )
    assert not check_training_stage_evidence.is_rerunnable_command(
        '"$PACKAGE_VENV/custom" check.py'
    )


def test_stage_evidence_accepts_quoted_compound_artifact_cells() -> None:
    assert check_training_stage_evidence.is_artifact_path(
        "`.cache/pkg/s0.json`; `models/pkg/tests/test_parity.py`"
    )

    artifact = (
        "`.cache/pkg/full-run/manifest.json`; "
        "`evaluation-path-parity: .cache/pkg/full-run/evaluation-path-parity.json`"
    )
    assert check_training_stage_evidence.s5_artifact_paths_are_valid(
        *check_training_stage_evidence.parse_s5_artifact_paths(artifact)
    )
    assert not check_training_stage_evidence.is_artifact_path(
        "`.cache/pkg/s0.json` trailing"
    )


@pytest.mark.parametrize(
    "artifact",
    [
        "placeholder; .cache/pkg/full-run/manifest.json; evaluation-path-parity: .cache/pkg/full-run/evaluation-path-parity.json",
        ".cache/pkg/full-run/manifest.json; placeholder; evaluation-path-parity: .cache/pkg/full-run/evaluation-path-parity.json",
        ".cache/pkg/full-run/manifest.json; evaluation-path-parity:; evaluation-path-parity: .cache/pkg/full-run/evaluation-path-parity.json",
    ],
)
def test_s5_artifact_rejects_invalid_compound_components(artifact: str) -> None:
    assert not check_training_stage_evidence.s5_artifact_paths_are_valid(
        *check_training_stage_evidence.parse_s5_artifact_paths(artifact)
    )


def test_s5_manifest_artifact_passes(tmp_path: Path) -> None:
    write_training_md(
        tmp_path,
        "layout-dm",
        f"""
# Training

## Reproduction Results

Package training reproduction is achieved with training-seed n=3.

{complete_stage_evidence_table()}
""",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == set()


def test_s5_valid_command_and_artifact_reject_placeholder_result(
    tmp_path: Path,
) -> None:
    table = complete_stage_evidence_table().replace(
        "training-seed n=3 accepted.", "<result>"
    )
    write_training_md(
        tmp_path,
        "layout-dm",
        f"""
# Training

## Reproduction Results

Package training reproduction is achieved with training-seed n=3.

{table}
""",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS5\tstage evidence row has a placeholder command, artifact, or result"
    }


@pytest.mark.parametrize(
    "placeholder",
    [
        "<gpu-index>",
        "<gpu-id>",
        "<your cache root>",
        "<your audit venv>",
        "<rico25\\|publaynet>",
        "<175000\\|400000>",
    ],
)
def test_complete_s5_accepts_allowed_command_placeholders(
    tmp_path: Path, placeholder: str
) -> None:
    table = complete_stage_evidence_table().replace(
        "`uv run train full`", f"`uv run train full --value={placeholder}`"
    )
    write_training_md(
        tmp_path,
        "layout-dm",
        f"## Reproduction Results\n\nPackage training reproduction is achieved with training-seed n=3.\n\n{table}",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == set()


def test_checkpoint_gate_ignores_claim_patterns_inside_evidence_tables(
    tmp_path: Path,
) -> None:
    table = stage_evidence_table_with_s5_changes(
        status="pending", artifact="pending", result="Pending: awaiting the rerun."
    ).replace("Pending: awaiting the rerun.", "training-seed n=3 was accepted.")
    write_training_md(tmp_path, "layout-dm", table)

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == set()


@pytest.mark.parametrize(
    "placeholder",
    [
        "<seed>",
        "<N>",
        "<family evaluator task>",
        "<command>",
        "<rico25 \\| publaynet>",
        "<unknown>",
    ],
)
def test_complete_s5_rejects_disallowed_command_placeholders(
    tmp_path: Path, placeholder: str
) -> None:
    table = complete_stage_evidence_table().replace(
        "`uv run train full`", f"`uv run train full --value={placeholder}`"
    )
    write_training_md(
        tmp_path,
        "layout-dm",
        f"## Reproduction Results\n\nPackage training reproduction is achieved with training-seed n=3.\n\n{table}",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS5\tstage evidence row has a placeholder command, artifact, or result"
    }


@pytest.mark.parametrize(
    ("command", "expected_invalid"),
    [
        ('uv run train full --seed="$SEED"', True),
        (
            "bash -c 'for SEED in 0 1 2; do uv run train full --seed=\"$SEED\"; done'",
            False,
        ),
        (
            "bash -c 'SEED=3; uv run train full --seed=\"$SEED\"'",
            False,
        ),
        ('bash -c \'ARM=""; uv run train full --seed=3 --arm="$ARM"\'', True),
        (
            "bash -c 'OUTPUT_DIR=; uv run train full --seed=3 --output=\"$OUTPUT_DIR\"'",
            True,
        ),
        (
            'bash -c \'ARM="$(true)"; uv run train full --seed=3 --arm="$ARM"\'',
            True,
        ),
        ("bash -c 'ARM=`true`; uv run train full --seed=3 --arm=\"$ARM\"'", True),
        (
            "bash -c 'uv run train full --seed=\"$SEED\"; SEED=3; :'",
            True,
        ),
        (
            "bash -c 'ARM=package; uv run train full --seed=3 --arm=\"$ARM\"'",
            False,
        ),
        ('uv run train full --seed=3 --output="$OUTPUT_DIR"', False),
        ('uv run train full --seed=3 --arm="$ARM"', True),
        ('uv run train full --seed=3 --commit="$SOURCE_COMMIT"', True),
        ('uv run train full --seed=3 --extra="$UNKNOWN"', True),
        (
            'bash -c \'for SEED in 1 "$OTHER"; do uv run train full --seed="$SEED"; done\'',
            True,
        ),
    ],
)
def test_complete_s5_shell_variables_need_assignment_or_machine_path_name(
    tmp_path: Path, command: str, expected_invalid: bool
) -> None:
    table = complete_stage_evidence_table().replace(
        "`uv run train full`", f"`{command}`"
    )
    write_training_md(
        tmp_path,
        "layout-dm",
        f"## Reproduction Results\n\nPackage training reproduction is achieved with training-seed n=3.\n\n{table}",
    )

    if expected_invalid:
        assert check_training_stage_evidence.current_entries(tmp_path) == {
            "models/layout-dm/TRAINING.md\tS5\tstage evidence row has a placeholder command, artifact, or result"
        }
    else:
        assert check_training_stage_evidence.current_entries(tmp_path) == set()


def test_complete_s5_does_not_infer_missing_model_specific_seed_flag(
    tmp_path: Path,
) -> None:
    write_training_md(
        tmp_path,
        "layout-dm",
        "## Reproduction Results\n\nPackage reproduction is accepted.\n\n"
        + complete_stage_evidence_table(),
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == set()


def test_incomplete_s5_command_is_not_subject_to_placeholder_rule(
    tmp_path: Path,
) -> None:
    table = stage_evidence_table_with_s5_changes(
        status="in-progress", artifact="pending", result="Pending: waiting for S4."
    ).replace("`uv run train full`", "`uv run train full --seed=<seed>`")
    write_training_md(
        tmp_path,
        "layout-dm",
        f"## Reproduction Results\n\nS5 is pending.\n\n{table}",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == set()


def test_condition_specific_stage_evidence_heading_is_parsed(
    tmp_path: Path,
) -> None:
    table = complete_stage_evidence_table().replace(
        "## Stage Evidence", "### CGL unconditional stage evidence"
    )
    write_training_md(
        tmp_path,
        "layout-dm",
        f"## Reproduction Results\n\nPackage training reproduction is achieved with training-seed n=3.\n\n{table}",
    )

    assert check_training_stage_evidence.parse_stage_evidence_sections(
        (tmp_path / "models" / "layout-dm" / "TRAINING.md").read_text(encoding="utf-8")
    )
    assert check_training_stage_evidence.current_entries(tmp_path) == set()


def test_s5_valid_artifact_still_checks_placeholder_cells(tmp_path: Path) -> None:
    table = complete_stage_evidence_table().replace(
        "`uv run train full`", "`<command>`"
    )
    table = table.replace("training-seed n=3 accepted.", "<result>")
    write_training_md(
        tmp_path,
        "layout-dm",
        f"""
# Training

## Reproduction Results

Package training reproduction is achieved with training-seed n=3.

{table}
""",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS5\tstage evidence row has a placeholder command, artifact, or result"
    }


def test_s5_claim_without_evaluation_path_parity_artifact_fails(
    tmp_path: Path,
) -> None:
    write_training_md(
        tmp_path,
        "layout-dm",
        f"""
# Training

## Reproduction Results

Package training reproduction is achieved with training-seed n=3.

{complete_stage_evidence_table().replace("; evaluation-path-parity: .cache/pkg/full-run/evaluation-path-parity.json", "")}
""",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS5\tS5 artifact must include an evaluation-path parity artifact reference"
    }


def test_s5_marker_without_path_fails_as_missing_reference(tmp_path: Path) -> None:
    table = complete_stage_evidence_table().replace(
        "evaluation-path-parity: .cache/pkg/full-run/evaluation-path-parity.json",
        "evaluation-path-parity:",
    )
    write_training_md(
        tmp_path,
        "layout-dm",
        f"""
# Training

## Reproduction Results

Package training reproduction is achieved with training-seed n=3.

{table}
""",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS5\tS5 artifact must include an evaluation-path parity artifact reference"
    }


def test_s5_reversed_artifact_order_and_part_quotes_pass() -> None:
    assert check_training_stage_evidence.parse_s5_artifact_paths(
        "`evaluation-path-parity: x.json`; `manifest.json`"
    ) == ("manifest.json", "x.json")


def test_s5_parity_reference_in_s4_does_not_satisfy_s5(tmp_path: Path) -> None:
    table = complete_stage_evidence_table()
    table = table.replace(
        "Loader stream parity passed.",
        "Loader stream parity passed; evaluation-path-parity: .cache/pkg/s4/parity.json",
    )
    table = table.replace(
        "; evaluation-path-parity: .cache/pkg/full-run/evaluation-path-parity.json",
        "",
    )
    write_training_md(
        tmp_path,
        "layout-dm",
        f"""
# Training

## Reproduction Results

Package training reproduction is achieved with training-seed n=3.

{table}
""",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS5\tS5 artifact must include an evaluation-path parity artifact reference"
    }


@pytest.mark.parametrize(
    "artifact",
    [
        ".cache/pkg/full-run/summary.csv",
        ".cache/pkg/full-run/notmanifest.json",
        "/tmp/full-run/manifest.json",
        "../outside/manifest.json",
        ".cache/pkg/../manifest.json",
        "https://github.com/creative-graphic-design/design-generators/issues/149#issuecomment-1",
    ],
)
def test_s5_artifact_requires_relative_manifest_path(
    tmp_path: Path,
    artifact: str,
) -> None:
    write_training_md(
        tmp_path,
        "layout-dm",
        f"""
# Training

## Reproduction Results

Package training reproduction is achieved with training-seed n=3.

{complete_stage_evidence_table().replace(".cache/pkg/full-run/manifest.json; evaluation-path-parity: .cache/pkg/full-run/evaluation-path-parity.json", f"{artifact}; evaluation-path-parity: .cache/pkg/full-run/evaluation-path-parity.json")}
""",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS5\tS5 artifact must cite a repository- or cache-relative manifest.json and evaluation-path parity artifact"
    }


def test_s5_artifact_rejects_same_manifest_and_parity_path() -> None:
    artifact = (
        ".cache/pkg/full-run/manifest.json; "
        "evaluation-path-parity: .cache/pkg/full-run/manifest.json"
    )

    assert not check_training_stage_evidence.s5_artifact_paths_are_valid(
        *check_training_stage_evidence.parse_s5_artifact_paths(artifact)
    )


@pytest.mark.parametrize(
    "artifact",
    ["pending", "<repo/cache-relative path or project issue/PR URL>"],
)
def test_s5_placeholder_artifact_uses_placeholder_violation(
    tmp_path: Path,
    artifact: str,
) -> None:
    write_training_md(
        tmp_path,
        "layout-dm",
        f"""
# Training

## Reproduction Results

Package training reproduction is achieved with training-seed n=3.

{complete_stage_evidence_table().replace(".cache/pkg/full-run/manifest.json; evaluation-path-parity: .cache/pkg/full-run/evaluation-path-parity.json", artifact)}
""",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS5\tstage evidence row has a placeholder command, artifact, or result"
    }


def test_s5_row_missing_uses_complete_row_violation(tmp_path: Path) -> None:
    table = "\n".join(
        line
        for line in complete_stage_evidence_table().splitlines()
        if not line.startswith("| S5 |")
    )
    write_training_md(
        tmp_path,
        "layout-dm",
        f"""
# Training

## Reproduction Results

Package training reproduction is achieved with training-seed n=3.

{table}
""",
    )

    entries = check_training_stage_evidence.current_entries(tmp_path)
    expected = (
        "models/layout-dm/TRAINING.md\tS5\tS5 result claim requires a complete "
        "evidence row for this stage: # Training ## Reproduction Results Package "
        "training reproduction is achieved with training-seed n=3 | # Training "
        "## Reproduction Results Package training reproduction is achieved with "
        'training-seed n=3. For unfinished work write "S5 is pending." or '
        '"S5 is not claimed.".'
    )
    assert entries == {expected}


def test_non_s5_artifact_rules_are_unchanged(tmp_path: Path) -> None:
    write_training_md(
        tmp_path,
        "layout-dm",
        f"""
# Training

## Reproduction Results

Package training reproduction is achieved with training-seed n=3.

{complete_stage_evidence_table().replace(".cache/pkg/s4/stream.jsonl", "https://github.com/creative-graphic-design/design-generators/issues/149#issuecomment-1")}
""",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == set()


def test_parse_stage_evidence_ignores_fenced_heading_and_table() -> None:
    evidence, duplicates = check_training_stage_evidence.parse_stage_evidence(
        f"""
```markdown
## Stage Evidence

| Stage | Command | Artifact | Result |
| --- | --- | --- | --- |
| S0 | placeholder | placeholder | placeholder |
```

{complete_stage_evidence_table()}
"""
    )

    assert sorted(evidence) == ["S0", "S1", "S2", "S3", "S4", "S5"]
    assert evidence["S0"].command == "`uv run pytest s0`"
    assert duplicates == set()


def test_fenced_reproduction_results_heading_does_not_satisfy_gate(
    tmp_path: Path,
) -> None:
    write_training_md(
        tmp_path,
        "layout-dm",
        f"""
# Training

```markdown
## Reproduction Results
```

S5 verdict is accepted.

{complete_stage_evidence_table()}
""",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\t*\tS5 result claim requires a Reproduction Results heading"
    }


@pytest.mark.parametrize(
    ("opening", "short_closing", "closing"),
    [("~~~", "````", "~~~~"), ("````", "```", "`````")],
)
def test_s5_claim_inside_commonmark_fence_is_ignored(
    opening: str, short_closing: str, closing: str
) -> None:
    text = (
        "S5 is pending.\n"
        f"{opening}text\n"
        "S5 is complete with training-seed n=3.\n"
        f"{short_closing}\n"
        "Still fenced.\n"
        f"{closing}\n"
    )

    prose = check_training_stage_evidence.training_prose_without_tables(text)

    assert "S5 is pending." in prose
    assert "S5 is complete with training-seed n=3." not in prose
    assert not check_training_stage_evidence.has_s5_claim(prose)


def test_s5_claim_with_complete_stage_evidence_passes(tmp_path: Path) -> None:
    write_training_md(
        tmp_path,
        "layout-dm",
        f"""
# Training

## Reproduction Results

Package training reproduction is achieved with training-seed n=3.

{complete_stage_evidence_table()}
""",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == set()


def test_s5_claim_missing_prior_stage_rows_fails(tmp_path: Path) -> None:
    write_training_md(
        tmp_path,
        "layout-dm",
        """
# Training

## Reproduction Results

S5 verdict: full-run statistical comparison is accepted at training-seed n=3.

## Stage Evidence

| Stage | Command | Status | Checkpoint Smoke Command | Full-run Config | Artifact | Result | Checkpoint Path | Checkpoint SHA-256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S5 | `uv run train full` | complete | not required | `models/layout-dm/configs/training/full.yaml` | `.cache/pkg/full-run/manifest.json; evaluation-path-parity: .cache/pkg/full-run/evaluation-path-parity.json` | PASS | not required | not required |
""",
    )

    entries = check_training_stage_evidence.current_entries(tmp_path)
    assert entries == {
        "models/layout-dm/TRAINING.md\tS0\tS5 marked complete requires exactly one row for every stage",
        "models/layout-dm/TRAINING.md\tS1\tS5 marked complete requires exactly one row for every stage",
        "models/layout-dm/TRAINING.md\tS2\tS5 marked complete requires exactly one row for every stage",
        "models/layout-dm/TRAINING.md\tS3\tS5 marked complete requires exactly one row for every stage",
        "models/layout-dm/TRAINING.md\tS4\tS5 marked complete requires exactly one row for every stage",
    }


def test_s5_claim_with_prose_only_evidence_cells_fails(tmp_path: Path) -> None:
    write_training_md(
        tmp_path,
        "layout-dm",
        """
# Training

## Reproduction Results

training-seed n=3 is accepted.

## Stage Evidence

| Stage | Command | Status | Checkpoint Smoke Command | Full-run Config | Artifact | Result | Checkpoint Path | Checkpoint SHA-256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S0 | passed manually | complete | not required | not required | passed manually | PASS | not required | not required |
| S1 | `uv run pytest s1` | complete | not required | not required | `.cache/pkg/s1.json` | PASS | not required | not required |
| S2 | `uv run pytest s2` | complete | not required | not required | `.cache/pkg/s2.json` | PASS | not required | not required |
| S3 | `uv run pytest s3` | complete | `uv run --package pkg --extra training traingen fit --config models/pkg/configs/training/full.yaml --trainer.max_epochs=1 --trainer.limit_train_batches=2 --trainer.limit_val_batches=2` | not required | `.cache/pkg/s3.json` | PASS | `.cache/pkg/s3/best.ckpt` | `aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa` |
| S4 | `uv run pytest s4` | complete | not required | not required | `.cache/pkg/s4.json` | PASS | not required | not required |
| S5 | `uv run train full` | complete | not required | `models/layout-dm/configs/training/full.yaml` | `.cache/pkg/full-run/manifest.json; evaluation-path-parity: .cache/pkg/full-run/evaluation-path-parity.json` | PASS | not required | not required |
""",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS0\tstage evidence row has a placeholder command, artifact, or result"
    }


@pytest.mark.parametrize(
    "claim",
    [
        "S5 verdict is accepted.",
        "s-5 verdict is accepted.",
        "Stage 5 verdict is accepted.",
        "The RICO25 result uses training-seed n=3.",
        "Training reproduction is achieved.",
        "The run is statistically equivalent.",
        "The full run statistical comparison is complete.",
        "The full-run statistical comparison is complete.",
    ],
)
def test_has_s5_claim_detects_each_claim_pattern(claim: str) -> None:
    assert check_training_stage_evidence.has_s5_claim(claim)


@pytest.mark.parametrize(
    "claim",
    [
        "S5 on PubLayNet v1.2 is reproduced.",
        "S5 with FID 3.21 is reproduced.",
    ],
)
def test_has_s5_claim_detects_decimal_periods(claim: str) -> None:
    assert check_training_stage_evidence.has_s5_claim(claim)


def test_has_s5_claim_allows_pending_clause_without_hiding_claim() -> None:
    assert check_training_stage_evidence.has_s5_claim(
        "Training reproduction is achieved for RICO25; model card update pending."
    )
    assert check_training_stage_evidence.has_s5_claim(
        "Training reproduction is achieved for RICO25, model card update pending."
    )
    assert not check_training_stage_evidence.has_s5_claim(
        "S5 full-run comparison is pending and is not claimed in this PR."
    )
    assert not check_training_stage_evidence.has_s5_claim(
        "training-seed n=3 is not claimed in this PR."
    )


def test_has_s5_claim_does_not_cross_sentence_boundaries() -> None:
    assert not check_training_stage_evidence.has_s5_claim(
        "S5 is not claimed. Magazine has complete S0-S4 evidence."
    )


def test_has_s5_claim_detects_wrapped_training_seed() -> None:
    assert check_training_stage_evidence.has_s5_claim(
        "The result is reported with training-seed\nn=3."
    )


def test_s5_claim_under_alternate_heading_requires_results_heading(
    tmp_path: Path,
) -> None:
    write_training_md(
        tmp_path,
        "layout-dm",
        f"""
# Training

## Results

S5 verdict is accepted.

{complete_stage_evidence_table()}
""",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\t*\tS5 result claim requires a Reproduction Results heading"
    }


def test_artifact_path_allows_project_github_urls() -> None:
    assert check_training_stage_evidence.is_artifact_path(
        "https://github.com/creative-graphic-design/design-generators/issues/149#issuecomment-5060415006"
    )


@pytest.mark.parametrize(
    "artifact",
    [
        "../outside/trace.json",
        "models/layout-dm/TRAINING.md",
        ".cache/pkg/../trace.json",
    ],
)
def test_artifact_path_rejects_traversal_and_self_reference(artifact: str) -> None:
    assert not check_training_stage_evidence.is_artifact_path(artifact)


@pytest.mark.parametrize("encoded_parent", ["%2e%2e", "%252e%252e"])
def test_artifact_path_rejects_encoded_github_traversal(encoded_parent: str) -> None:
    artifact = (
        "https"
        + "://"
        + "github.com"
        + "/creative-graphic-design/design-generators/blob/main/models/pkg/"
        + encoded_parent
        + "/other/manifest.json"
    )

    assert not check_training_stage_evidence.is_artifact_path(artifact)


def test_duplicate_stage_rows_are_violations(tmp_path: Path) -> None:
    table = complete_stage_evidence_table()
    s0 = next(line for line in table.splitlines() if line.startswith("| S0 |"))
    table = table.replace(
        s0, f"{s0}\n{s0.replace('.cache/pkg/s0.json', '.cache/pkg/s0-copy.json')}"
    )
    write_training_md(
        tmp_path,
        "layout-dm",
        f"""
# Training

## Reproduction Results

training-seed n=3 is accepted.

## Stage Evidence

{table}
""",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS0\tstage evidence table contains duplicate rows for this stage"
    }


def test_pending_s5_text_without_result_claim_does_not_require_evidence(
    tmp_path: Path,
) -> None:
    write_training_md(
        tmp_path,
        "layout-dm",
        """
# Training

## Reproduction Results

S5 full-run comparison is pending and is not claimed in this PR.
""",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == set()


def test_incomplete_s5_allows_a_planned_command_and_checked_in_config(
    tmp_path: Path,
) -> None:
    table = stage_evidence_table_with_s5_changes(
        status="in-progress", artifact="pending", result="Pending: waiting for S4."
    )
    write_training_md(
        tmp_path,
        "layout-dm",
        f"## Reproduction Results\n\nFull-run comparison evidence is recorded below.\n\n{table}",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == set()


@pytest.mark.parametrize(
    ("artifact", "result"),
    [
        ("pending", "Three primary metrics pass."),
        (
            ".cache/pkg/full-run/manifest.json; evaluation-path-parity: .cache/pkg/full-run/evaluation-path-parity.json",
            "Pending: waiting for S4.",
        ),
        (
            ".cache/pkg/full-run/manifest.json; evaluation-path-parity: <receipt path>",
            "Pending: waiting for S4.",
        ),
    ],
)
def test_incomplete_s5_rejects_concrete_artifact_or_completed_result(
    tmp_path: Path, artifact: str, result: str
) -> None:
    table = stage_evidence_table_with_s5_changes(
        status="pending", artifact=artifact, result=result
    )
    write_training_md(tmp_path, "layout-dm", table)

    assert {
        "models/layout-dm/TRAINING.md\tS5\tincomplete S5 Status conflicts with a concrete Artifact or completed Result"
    }.issubset(check_training_stage_evidence.current_entries(tmp_path))


def test_incomplete_s5_table_without_command_rejects_concrete_artifact(
    tmp_path: Path,
) -> None:
    write_training_md(
        tmp_path,
        "layout-dm",
        "### Dataset Stage Evidence\n\n"
        "| Stage | Status | Artifact | Result |\n"
        "| ----- | ------ | -------- | ------ |\n"
        "| S5 | pending | .cache/pkg/full-run/manifest.json; "
        "evaluation-path-parity: .cache/pkg/full-run/evaluation-path-parity.json | "
        "Pending: waiting for S4. |\n",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS5\tincomplete S5 Status conflicts with a concrete Artifact or completed Result"
    }


@pytest.mark.parametrize(
    ("original", "replacement", "stage"),
    [
        (
            "Static config parity passed.",
            "Pending: waiting for S1.",
            "S0",
        ),
        (
            "training-seed n=3 accepted.",
            "Pending: waiting for S4.",
            "S5",
        ),
    ],
)
def test_complete_stage_rejects_not_yet_results(
    tmp_path: Path, original: str, replacement: str, stage: str
) -> None:
    table = complete_stage_evidence_table().replace(original, replacement)
    write_training_md(tmp_path, "layout-dm", table)

    assert any(
        entry.startswith(
            f"models/layout-dm/TRAINING.md\t{stage}\tstage evidence row has a placeholder command, artifact, or result"
        )
        for entry in check_training_stage_evidence.current_entries(tmp_path)
    )


@pytest.mark.parametrize(
    "claim",
    [
        "S5 reproduction for Magazine is pending, while RICO is complete.",
        "S5 without extra tuning is complete.",
        "S5 is not pending; it is complete.",
    ],
)
def test_incomplete_s5_rejects_compound_prose_claims(
    tmp_path: Path, claim: str
) -> None:
    write_training_md(
        tmp_path,
        "layout-dm",
        f"## Reproduction Results\n\n{claim}\n\n"
        f"{stage_evidence_table_with_s5_changes(status='pending', artifact='pending', result='Pending: waiting for S4.')}",
    )

    entries = check_training_stage_evidence.current_entries(tmp_path)
    assert any(
        "S5 prose claim requires Stage Evidence Status complete" in x for x in entries
    )


def test_incomplete_s5_accepts_unresolved_artifact_and_result_placeholders(
    tmp_path: Path,
) -> None:
    table = stage_evidence_table_with_s5_changes(
        status="in-progress",
        artifact="<manifest path>; evaluation-path-parity: <receipt path>",
        result="<pending result>",
    )
    write_training_md(tmp_path, "layout-dm", table)

    assert check_training_stage_evidence.current_entries(tmp_path) == set()


def test_incomplete_s5_accepts_pending_prose_and_structured_result_tables(
    tmp_path: Path,
) -> None:
    table = stage_evidence_table_with_s5_changes(
        status="pending", artifact="pending", result="Pending: waiting for S4."
    )
    write_training_md(
        tmp_path,
        "layout-dm",
        "## Reproduction Results\n\nS5 is pending.\n\n"
        "| Dataset | Result |\n| --- | --- |\n| RICO | training-seed n=3 accepted |\n\n"
        "```text\nS5 reproduction is complete.\n```\n\n"
        f"{table}",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == set()


def test_stage_evidence_status_values_use_a_closed_set(tmp_path: Path) -> None:
    table = complete_stage_evidence_table().replace(
        "| S0 | `uv run pytest s0` | complete |",
        "| S0 | `uv run pytest s0` | finished |",
    )
    write_training_md(tmp_path, "layout-dm", table)

    assert {
        "models/layout-dm/TRAINING.md\tS0\tstage evidence status must be pending, in-progress, or complete"
    }.issubset(check_training_stage_evidence.current_entries(tmp_path))


def test_missing_stage_evidence_status_column_is_rejected(tmp_path: Path) -> None:
    lines = complete_stage_evidence_table().splitlines()
    headers: list[str] = []
    status_index: int | None = None
    for index, line in enumerate(lines):
        if not line.lstrip().startswith("|"):
            continue
        cells = check_training_stage_evidence.split_markdown_row(line)
        if headers and check_training_stage_evidence.is_table_delimiter(line):
            assert status_index is not None
            cells.pop(status_index)
            lines[index] = "| " + " | ".join(cells) + " |"
            continue

        if not headers and "Status" in cells:
            headers = cells
            status_index = cells.index("Status")
            cells.pop(status_index)
            lines[index] = "| " + " | ".join(cells) + " |"
            continue
        if (
            headers
            and cells
            and cells[0].upper() in check_training_stage_evidence.STAGES
        ):
            assert status_index is not None
            cells.pop(status_index)
            lines[index] = "| " + " | ".join(cells) + " |"

    write_training_md(tmp_path, "layout-dm", "\n".join(lines))
    assert any(
        "Stage Evidence table requires a Status column" in entry
        for entry in check_training_stage_evidence.current_entries(tmp_path)
    )


def test_stage_evidence_table_detection_uses_section_and_stage_header() -> None:
    missing_status = """\
### CGL refinement-conditioned stage evidence

| Stage | Artifact | Result |
| ----- | -------- | ------ |
| S1 | .cache/refinement/s1.json | PASS |

### Supplemental results

| Stage | Artifact | Result |
| ----- | -------- | ------ |
| S2 | .cache/other/s2.json | PASS |
"""
    with_status = (
        missing_status.replace(
            "| Stage | Artifact | Result |", "| Stage | Status | Artifact | Result |", 1
        )
        .replace(
            "| ----- | -------- | ------ |", "| ----- | ------ | -------- | ------ |", 1
        )
        .replace(
            "| S1 | .cache/refinement/s1.json | PASS |",
            "| S1 | complete | .cache/refinement/s1.json | PASS |",
            1,
        )
    )

    assert not check_training_stage_evidence.has_stage_evidence_status_column(
        missing_status
    )
    assert check_training_stage_evidence.has_stage_evidence_status_column(with_status)


def test_stage_evidence_table_detection_rule() -> None:
    table_lines = [
        "| Stage | Artifact | Result |",
        "| ----- | -------- | ------ |",
        "| S1 | .cache/refinement/s1.json | PASS |",
    ]

    assert check_training_stage_evidence.is_stage_evidence_table(
        "CGL refinement-conditioned stage evidence", table_lines, 0
    )
    assert not check_training_stage_evidence.is_stage_evidence_table(
        "Supplemental results", table_lines, 0
    )
    assert not check_training_stage_evidence.is_stage_evidence_table(
        "CGL refinement-conditioned stage evidence",
        ["| Artifact | Result |", "| -------- | ------ |"],
        0,
    )
    assert not check_training_stage_evidence.is_stage_evidence_table(
        "CGL refinement-conditioned stage evidence",
        ["| Stage | Artifact | Result |", "not a table delimiter"],
        0,
    )


def test_supplemental_stage_table_requires_status_column(tmp_path: Path) -> None:
    write_training_md(
        tmp_path,
        "layout-dm",
        "### CGL refinement-conditioned stage evidence\n\n"
        "| Stage | Artifact | Result |\n"
        "| ----- | -------- | ------ |\n"
        "| S1 | .cache/refinement/s1.json | PASS |\n",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\t*\tStage Evidence table requires a Status column"
    }


def test_supplemental_stage_table_rejects_invalid_status_value(tmp_path: Path) -> None:
    write_training_md(
        tmp_path,
        "layout-dm",
        "### CGL refinement-conditioned stage evidence\n\n"
        "| Stage | Status | Artifact | Result |\n"
        "| ----- | ------ | -------- | ------ |\n"
        "| S1 | finished | .cache/refinement/s1.json | PASS |\n",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS1\tstage evidence status must be pending, in-progress, or complete"
    }


def test_stage_status_is_validated_when_stage_cell_is_blank(tmp_path: Path) -> None:
    write_training_md(
        tmp_path,
        "layout-dm",
        "### Supplemental Stage Evidence\n\n"
        "| Stage | Status | Artifact | Result |\n"
        "| ----- | ------ | -------- | ------ |\n"
        "|  | done | .cache/supplemental.json | PASS |\n",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\t*\tstage evidence status must be pending, in-progress, or complete"
    }


def test_stage_status_is_validated_for_diagnostic_stage_labels(
    tmp_path: Path,
) -> None:
    write_training_md(
        tmp_path,
        "layout-dm",
        "### Dataset Stage Evidence\n\n"
        "| Stage | Status | Command | Artifact | Result |\n"
        "| ----- | ------ | ------- | -------- | ------ |\n"
        "| S3 natural | run | `uv run pytest s3` | .cache/s3.json | PASS |\n",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS3 NATURAL\tstage evidence status must be pending, in-progress, or complete"
    }


def test_stage_status_only_table_cannot_claim_complete_s5(tmp_path: Path) -> None:
    write_training_md(
        tmp_path,
        "layout-dm",
        "## Reproduction Results\n\nS5 evidence is described below.\n\n"
        "### PKU Stage Evidence\n\n"
        "| Stage | Status |\n| ----- | ------ |\n| S5 | complete |\n",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS5\tcomplete S5 row requires Command, Artifact, and Result columns"
    }


def test_pipe_prefixed_prose_claim_is_not_removed_as_a_table() -> None:
    claim = "| S5 reproduction is complete."

    assert check_training_stage_evidence.training_prose_without_tables(claim) == claim
    assert check_training_stage_evidence.s5_claim_clauses(claim) == (claim,)


def test_complete_s3_accepts_a_checked_in_full_run_config(tmp_path: Path) -> None:
    table = complete_stage_evidence_table().replace(
        "| not required | `.cache/pkg/s3/metrics.csv` | Multi-batch deterministic run passed.",
        "| `models/pkg/configs/training/full.yaml` | `.cache/pkg/s3/metrics.csv` | Multi-batch deterministic run passed.",
    )
    path = write_training_md(tmp_path, "layout-dm", table)
    rows, _duplicates = check_training_stage_evidence.parse_stage_evidence(
        path.read_text(encoding="utf-8")
    )

    assert check_training_stage_evidence.stage_evidence_row_is_complete(
        rows["S3"], tmp_path, "layout-dm"
    )


def test_s5_accepts_tracked_manifest_and_free_text_checkpoint_fields(
    tmp_path: Path,
) -> None:
    table = (
        complete_stage_evidence_table()
        .replace(
            ".cache/pkg/full-run/manifest.json",
            Path(
                "models", "layout-dm", "tests", "vendor_parity", "manifest.json"
            ).as_posix(),
        )
        .replace(
            "| training-seed n=3 accepted. | — | — |",
            "| training-seed n=3 accepted. | Per-run checkpoints are listed in results.json. | SHA-256 values are in results.json. |",
        )
    )
    write_training_md(
        tmp_path,
        "layout-dm",
        f"## Reproduction Results\n\nFull-run evidence is recorded below.\n\n{table}",
    )
    manifest = tmp_path / Path(
        "models", "layout-dm", "tests", "vendor_parity", "manifest.json"
    )
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}\n", encoding="utf-8")
    subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "add",
            "--",
            manifest.relative_to(tmp_path).as_posix(),
        ],
        check=True,
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == set()


def test_s5_prose_claim_conflicts_with_incomplete_table_status(tmp_path: Path) -> None:
    table = stage_evidence_table_with_s5_changes(
        status="pending", artifact="pending", result="Pending: waiting for S4."
    )
    write_training_md(
        tmp_path,
        "layout-dm",
        f"## Reproduction Results\n\nS5 reproduction is complete.\n\n{table}",
    )

    assert any(
        "S5 prose claim requires Stage Evidence Status complete" in entry
        for entry in check_training_stage_evidence.current_entries(tmp_path)
    )


def test_s5_complete_requires_checked_in_full_run_config(tmp_path: Path) -> None:
    table = complete_stage_evidence_table().replace(
        "| S5 | `uv run train full` | complete | not required | `models/pkg/configs/training/full.yaml` |",
        "| S5 | `uv run train full` | complete | not required | `models/pkg/configs/training/<full-run>.yaml` |",
    )
    write_training_md(
        tmp_path,
        "layout-dm",
        f"## Reproduction Results\n\nFull-run comparison evidence is recorded below.\n\n{table}",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS5\tS5 complete evidence requires a checked-in repository-relative full-run config"
    }


def test_artifact_existence_checks_tracked_repository_paths_only(
    tmp_path: Path,
) -> None:
    training_path = write_training_md(tmp_path, "layout-dm", "# Training\n")
    artifact = (
        tmp_path / "models" / "layout-dm" / "tests" / "vendor_parity" / "manifest.json"
    )
    artifact.parent.mkdir(parents=True)
    artifact.write_text("{}\n", encoding="utf-8")

    assert not check_training_stage_evidence.artifact_path_exists_if_tracked(
        "models/layout-dm/tests/vendor_parity/manifest.json", tmp_path
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "add",
            "--",
            artifact.relative_to(tmp_path).as_posix(),
        ],
        check=True,
    )
    assert check_training_stage_evidence.artifact_path_exists_if_tracked(
        "models/layout-dm/tests/vendor_parity/manifest.json", tmp_path
    )
    assert check_training_stage_evidence.artifact_path_exists_if_tracked(
        ".cache/layout-dm/full-run/not-created.json", tmp_path
    )
    assert training_path.is_file()


def test_status_column_is_resolved_by_header_name(tmp_path: Path) -> None:
    table = complete_stage_evidence_table()
    table = table.replace(
        "| Stage | Command | Status | Checkpoint Smoke Command | Full-run Config | Artifact | Result",
        "| Status | Stage | Command | Checkpoint Smoke Command | Full-run Config | Artifact | Result",
    )
    table = table.replace(
        "| S0 | `uv run pytest s0` | complete |",
        "| complete | S0 | `uv run pytest s0` |",
    )
    write_training_md(tmp_path, "layout-dm", table)

    rows, _duplicates = check_training_stage_evidence.parse_stage_evidence(table)
    assert rows["S0"].status == "complete"


def test_check_fails_on_unexpected_and_stale_baseline_entries(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_training_md(
        tmp_path,
        "layout-dm",
        """
# Training

## Reproduction Results

training-seed n=3 is accepted.
""",
    )
    baseline = tmp_path / "baseline.txt"
    baseline.write_text("models/old/TRAINING.md\tS0\told\n", encoding="utf-8")

    assert (
        check_training_stage_evidence.check_training_stage_evidence(tmp_path, baseline)
        == 1
    )

    stderr = capsys.readouterr().err
    assert "New training stage evidence violations" in stderr
    assert "Stale training stage evidence baseline entries" in stderr


def test_check_passes_when_baseline_matches(tmp_path: Path) -> None:
    write_training_md(
        tmp_path,
        "layout-flow",
        f"""
# Training

## Reproduction Results

training-seed n=3 is accepted.

{complete_stage_evidence_table()}
""",
    )
    baseline = tmp_path / "baseline.txt"
    baselines.write_entry_baseline(
        baseline, check_training_stage_evidence.current_entries(tmp_path)
    )

    assert (
        check_training_stage_evidence.check_training_stage_evidence(tmp_path, baseline)
        == 0
    )


def test_pre_rule_s5_artifact_gap_can_be_baselined(tmp_path: Path) -> None:
    write_training_md(
        tmp_path,
        "layout-flow",
        f"""
# Training

## Reproduction Results

training-seed n=3 is accepted.

{complete_stage_evidence_table().replace("; evaluation-path-parity: .cache/pkg/full-run/evaluation-path-parity.json", "")}
""",
    )
    baseline = tmp_path / "baseline.txt"
    baselines.write_entry_baseline(
        baseline, check_training_stage_evidence.current_entries(tmp_path)
    )

    assert (
        check_training_stage_evidence.check_training_stage_evidence(tmp_path, baseline)
        == 0
    )


def write_checkpoint_grandfather_baseline(root: Path, path: Path, text: str) -> None:
    baseline = (
        root / check_training_stage_evidence.CHECKPOINT_GATE_BASELINE_RELATIVE_PATH
    )
    baseline.parent.mkdir(parents=True, exist_ok=True)
    relative_path = path.relative_to(root).as_posix()
    baseline.write_text(
        f"{relative_path}\t{check_training_stage_evidence.s5_record_signature(text)}\n",
        encoding="utf-8",
    )


def test_grandfathered_s5_record_keeps_its_existing_missing_checkpoint_evidence(
    tmp_path: Path,
) -> None:
    text = f"""
# Training

## Reproduction Results

Package training reproduction is achieved with training-seed n=3.

{complete_stage_evidence_table(checkpoint_fields=False)}
"""
    path = write_training_md(tmp_path, "layout-dm", text)
    write_checkpoint_grandfather_baseline(
        tmp_path, path, path.read_text(encoding="utf-8")
    )
    manifest = tmp_path / ".cache" / "pkg" / "full-run" / "manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text('{"source_commit":"existing"}\n', encoding="utf-8")

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == set()


def test_new_s5_record_without_checkpoint_smoke_fails(tmp_path: Path) -> None:
    old_text = f"""
# Training

## Reproduction Results

Package training reproduction is achieved with training-seed n=3.

{complete_stage_evidence_table(checkpoint_fields=False)}
"""
    path = write_training_md(tmp_path, "layout-dm", old_text)
    write_checkpoint_grandfather_baseline(
        tmp_path, path, path.read_text(encoding="utf-8")
    )
    new_text = old_text.replace(
        "training-seed n=3 accepted.", "training-seed n=4 accepted."
    )
    path.write_text(new_text, encoding="utf-8")

    checkpoint_gap = {
        "models/layout-dm/TRAINING.md\tS3\t"
        + check_training_stage_evidence.CHECKPOINT_SMOKE_VIOLATION
    }
    assert (
        check_training_stage_evidence.checkpoint_gate_entries(tmp_path)
        == checkpoint_gap
    )
    baseline = tmp_path / "baseline.txt"
    baselines.write_entry_baseline(
        baseline, check_training_stage_evidence.current_entries(tmp_path)
    )
    assert (
        check_training_stage_evidence.check_training_stage_evidence(tmp_path, baseline)
        == 1
    )


def test_first_s5_claim_without_checkpoint_smoke_fails(tmp_path: Path) -> None:
    write_training_md(
        tmp_path,
        "layout-dm",
        f"""
# Training

## Reproduction Results

Package training reproduction is achieved with training-seed n=3.

{complete_stage_evidence_table(checkpoint_fields=False)}
""",
    )

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS3\t"
        + check_training_stage_evidence.CHECKPOINT_SMOKE_VIOLATION
    }


def test_pre_rule_full_run_checkpoint_passes_with_unreachable_source_commit(
    tmp_path: Path,
) -> None:
    write_full_run_checkpoint_evidence(
        tmp_path, "layout-dm", "2026-10-26T14:07:59+09:00"
    )
    manifest = tmp_path / ".cache" / "pkg" / "full-run" / "manifest.json"
    source_commit = json.loads(manifest.read_text(encoding="utf-8"))["source_commit"]
    manifest.unlink()
    training_md = tmp_path / "models" / "layout-dm" / "TRAINING.md"
    original = training_md.read_text(encoding="utf-8")
    unreachable_commit = "f" * 40
    updated = original.replace(
        f"source_commit={source_commit}", f"source_commit={unreachable_commit}"
    )
    assert updated != original
    training_md.write_text(
        updated,
        encoding="utf-8",
    )

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == set()
    assert check_training_stage_evidence.current_entries(tmp_path) == set()


def test_pre_rule_full_run_checkpoint_rejects_missing_source_commit(
    tmp_path: Path,
) -> None:
    path = write_full_run_checkpoint_evidence(
        tmp_path, "layout-dm", "2026-10-26T14:07:59+09:00"
    )
    original = path.read_text(encoding="utf-8")
    source_commit = next(
        part.removeprefix("source_commit=")
        for part in original.split()
        if part.startswith("source_commit=")
    )
    path.write_text(
        original.replace(
            f"source_commit={source_commit}", "source commit not recorded"
        ),
        encoding="utf-8",
    )

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS3\t"
        + check_training_stage_evidence.CHECKPOINT_SMOKE_VIOLATION
    }


def test_pre_rule_full_run_checkpoint_requires_smoke_command_to_be_not_required(
    tmp_path: Path,
) -> None:
    write_full_run_checkpoint_evidence(
        tmp_path, "layout-dm", "2026-10-26T14:07:59+09:00"
    )
    training_md = tmp_path / "models" / "layout-dm" / "TRAINING.md"
    original = training_md.read_text(encoding="utf-8")
    updated = original.replace(
        "| S3 | `uv run pytest s3-trajectory` | complete | `not required` |",
        "| S3 | `uv run pytest s3-trajectory` | complete | `not recorded` |",
    )
    assert updated != original
    training_md.write_text(
        updated,
        encoding="utf-8",
    )

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS3\t"
        + check_training_stage_evidence.CHECKPOINT_SMOKE_VIOLATION
    }


def test_pre_rule_s5_claim_accepts_the_default_model_checkpoint(tmp_path: Path) -> None:
    write_full_run_checkpoint_evidence(
        tmp_path,
        "layout-dm",
        "2026-10-26T14:07:59+09:00",
        ".cache/pkg/full-run/checkpoints/epoch=0-step=12.ckpt",
        "trainer:\n  max_epochs: 10\n",
    )

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == set()


def test_pre_rule_s5_claim_accepts_save_all_top_k(tmp_path: Path) -> None:
    write_full_run_checkpoint_evidence(
        tmp_path,
        "layout-dm",
        "2026-10-26T14:07:59+09:00",
        config_text=(
            "trainer:\n"
            "  callbacks:\n"
            "    - class_path: lightning.pytorch.callbacks.ModelCheckpoint\n"
            "      init_args:\n"
            "        save_top_k: -1\n"
            "        filename: best\n"
        ),
    )

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == set()


def test_pre_rule_s5_claim_without_smoke_or_full_run_checkpoint_fails(
    tmp_path: Path,
) -> None:
    table = complete_stage_evidence_table(checkpoint_fields=False).replace(
        "uv run --package pkg --extra training traingen fit --config "
        "models/pkg/configs/training/full.yaml --trainer.max_epochs=1 "
        "--trainer.limit_train_batches=2 --trainer.limit_val_batches=2",
        "not required",
    )
    write_training_md(
        tmp_path,
        "layout-dm",
        f"# Training\n\n## Reproduction Results\n\n"
        f"Package training reproduction is achieved with training-seed n=3.\n"
        f"{table}",
    )
    manifest = tmp_path / ".cache" / "pkg" / "full-run" / "manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        '{"config":"models/layout-dm/configs/training/full.yaml",'
        '"source_commit":"0000000000000000000000000000000000000000",'
        '"launched_at":"2026-10-26T14:07:59+09:00","artifacts":{}}\n',
        encoding="utf-8",
    )

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS3\t"
        + check_training_stage_evidence.CHECKPOINT_SMOKE_VIOLATION
    }


def test_post_rule_s5_claim_rejects_full_run_checkpoint_without_smoke(
    tmp_path: Path,
) -> None:
    write_full_run_checkpoint_evidence(
        tmp_path, "layout-dm", "2026-10-26T14:08:00+09:00"
    )

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS3\t"
        + check_training_stage_evidence.CHECKPOINT_SMOKE_VIOLATION
    }


def test_post_rule_s5_claim_rejects_cutoff_in_utc_without_smoke(
    tmp_path: Path,
) -> None:
    write_full_run_checkpoint_evidence(tmp_path, "layout-dm", "2026-10-26T05:08:00Z")

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS3\t"
        + check_training_stage_evidence.CHECKPOINT_SMOKE_VIOLATION
    }


def test_pre_rule_full_run_checkpoint_rejects_last_checkpoint(tmp_path: Path) -> None:
    write_full_run_checkpoint_evidence(
        tmp_path,
        "layout-dm",
        "2026-10-26T14:07:59+09:00",
        ".cache/pkg/full-run/checkpoints/last-v1.ckpt",
    )

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS3\t"
        + check_training_stage_evidence.CHECKPOINT_SMOKE_VIOLATION
    }


def test_pre_rule_full_run_checkpoint_rejects_mismatched_launch_timestamp(
    tmp_path: Path,
) -> None:
    path = write_full_run_checkpoint_evidence(
        tmp_path, "layout-dm", "2026-10-26T14:07:59+09:00"
    )
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "manifest launched_at=2026-10-26T14:07:59+09:00; source_commit=",
            "manifest launched_at=2026-10-26T14:07:58+09:00; source_commit=",
        ),
        encoding="utf-8",
    )

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS3\t"
        + check_training_stage_evidence.CHECKPOINT_SMOKE_VIOLATION
    }


def test_pre_rule_full_run_checkpoint_rejects_manifest_mismatch(tmp_path: Path) -> None:
    write_full_run_checkpoint_evidence(
        tmp_path, "layout-dm", "2026-10-26T14:07:59+09:00"
    )
    manifest = tmp_path / ".cache" / "pkg" / "full-run" / "manifest.json"
    manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
    manifest_data["source_commit"] = "0" + manifest_data["source_commit"]
    manifest.write_text(
        json.dumps(manifest_data),
        encoding="utf-8",
    )

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS3\t"
        + check_training_stage_evidence.CHECKPOINT_SMOKE_VIOLATION
    }


@pytest.mark.parametrize(
    "extra_argument",
    [
        "-c models/layout-dm/configs/training/smoke.yaml",
        "--trainer '{\"enable_checkpointing\": false}'",
        '--trainer={"callbacks":[]}',
        "--ckpt_path .cache/pkg/resume.ckpt",
        "--model.batch_size=1",
        "--data.batch_size=1",
        "--print_config",
        "--trainer.max_epochs 1",
    ],
)
def test_checkpoint_smoke_rejects_arguments_outside_the_allowlist(
    tmp_path: Path, extra_argument: str
) -> None:
    table = complete_stage_evidence_table().replace(
        "--trainer.limit_val_batches=2` |",
        f"--trainer.limit_val_batches=2 {extra_argument}` |",
    )
    path = write_training_md(tmp_path, "layout-dm", table)
    evidence, _duplicates = check_training_stage_evidence.parse_stage_evidence(
        path.read_text(encoding="utf-8")
    )

    assert not check_training_stage_evidence.is_bounded_production_checkpoint_smoke(
        evidence["S3"], evidence["S5"], "layout-dm", tmp_path
    )


def test_checkpoint_smoke_allows_validation_every_epoch_override(
    tmp_path: Path,
) -> None:
    table = complete_stage_evidence_table().replace(
        "--trainer.limit_val_batches=2` |",
        "--trainer.limit_val_batches=2 --trainer.check_val_every_n_epoch=1` |",
    )
    path = write_training_md(tmp_path, "layout-dm", table)
    evidence, _duplicates = check_training_stage_evidence.parse_stage_evidence(
        path.read_text(encoding="utf-8")
    )

    assert check_training_stage_evidence.is_bounded_production_checkpoint_smoke(
        evidence["S3"], evidence["S5"], "layout-dm", tmp_path
    )


@pytest.mark.parametrize(
    "prefix",
    [
        "echo ",
        "uv run --package pkg --extra training echo ",
    ],
)
def test_checkpoint_smoke_requires_a_production_entry_point(
    tmp_path: Path, prefix: str
) -> None:
    table = complete_stage_evidence_table().replace(
        "uv run --package pkg --extra training traingen fit",
        f"{prefix}traingen fit",
    )
    path = write_training_md(tmp_path, "layout-dm", table)
    evidence, _duplicates = check_training_stage_evidence.parse_stage_evidence(
        path.read_text(encoding="utf-8")
    )

    assert not check_training_stage_evidence.is_bounded_production_checkpoint_smoke(
        evidence["S3"], evidence["S5"], "layout-dm", tmp_path
    )


def test_checkpoint_smoke_rejects_multiple_config_arguments(tmp_path: Path) -> None:
    table = complete_stage_evidence_table().replace(
        "--trainer.limit_val_batches=2` |",
        "--trainer.limit_val_batches=2 --config models/layout-dm/configs/training/other.yaml` |",
    )
    path = write_training_md(tmp_path, "layout-dm", table)
    evidence, _duplicates = check_training_stage_evidence.parse_stage_evidence(
        path.read_text(encoding="utf-8")
    )

    assert not check_training_stage_evidence.is_bounded_production_checkpoint_smoke(
        evidence["S3"], evidence["S5"], "layout-dm", tmp_path
    )


@pytest.mark.parametrize(
    "checkpoint_path",
    [
        ".cache/pkg/s3/checkpoints/last.ckpt",
        ".cache/pkg/s3/checkpoints/last-v1.ckpt",
        ".cache/pkg/s3/checkpoints/last-best.ckpt",
    ],
)
def test_checkpoint_smoke_rejects_last_checkpoint(
    tmp_path: Path, checkpoint_path: str
) -> None:
    table = complete_stage_evidence_table().replace(
        ".cache/pkg/s3/checkpoints/best.ckpt", checkpoint_path
    )
    path = write_training_md(tmp_path, "layout-dm", table)
    evidence, _duplicates = check_training_stage_evidence.parse_stage_evidence(
        path.read_text(encoding="utf-8")
    )

    assert not check_training_stage_evidence.is_bounded_production_checkpoint_smoke(
        evidence["S3"], evidence["S5"], "layout-dm", tmp_path
    )


def test_checkpoint_smoke_rejects_path_outside_callback_filename_pattern(
    tmp_path: Path,
) -> None:
    table = complete_stage_evidence_table().replace(
        ".cache/pkg/s3/checkpoints/best.ckpt",
        ".cache/pkg/s3/checkpoints/other.ckpt",
    )
    path = write_training_md(tmp_path, "layout-dm", table)
    evidence, _duplicates = check_training_stage_evidence.parse_stage_evidence(
        path.read_text(encoding="utf-8")
    )

    assert not check_training_stage_evidence.is_bounded_production_checkpoint_smoke(
        evidence["S3"], evidence["S5"], "layout-dm", tmp_path
    )


def test_checkpoint_smoke_accepts_an_unmonitored_top_k_callback(
    tmp_path: Path,
) -> None:
    table = complete_stage_evidence_table()
    path = write_training_md(tmp_path, "layout-dm", table)
    config_path = (
        tmp_path / "models" / "layout-dm" / "configs" / "training" / "full.yaml"
    )
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace(
            "monitor: val_loss", "monitor: null"
        ),
        encoding="utf-8",
    )
    evidence, _duplicates = check_training_stage_evidence.parse_stage_evidence(
        path.read_text(encoding="utf-8")
    )

    assert check_training_stage_evidence.is_bounded_production_checkpoint_smoke(
        evidence["S3"], evidence["S5"], "layout-dm", tmp_path
    )


def test_checkpoint_smoke_accepts_the_implicit_default_top_k_callback(
    tmp_path: Path,
) -> None:
    table = complete_stage_evidence_table().replace(
        ".cache/pkg/s3/checkpoints/best.ckpt",
        ".cache/pkg/s3/checkpoints/epoch=0-step=2.ckpt",
    )
    path = write_training_md(tmp_path, "layout-dm", table)
    config_path = (
        tmp_path / "models" / "layout-dm" / "configs" / "training" / "full.yaml"
    )
    config_path.write_text("trainer:\n  enable_checkpointing: true\n", encoding="utf-8")
    evidence, _duplicates = check_training_stage_evidence.parse_stage_evidence(
        path.read_text(encoding="utf-8")
    )

    assert check_training_stage_evidence.is_bounded_production_checkpoint_smoke(
        evidence["S3"], evidence["S5"], "layout-dm", tmp_path
    )


def test_checkpoint_smoke_rejects_disabled_checkpointing(tmp_path: Path) -> None:
    table = complete_stage_evidence_table()
    path = write_training_md(tmp_path, "layout-dm", table)
    config_path = (
        tmp_path / "models" / "layout-dm" / "configs" / "training" / "full.yaml"
    )
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace(
            "trainer:\n", "trainer:\n  enable_checkpointing: false\n"
        ),
        encoding="utf-8",
    )
    evidence, _duplicates = check_training_stage_evidence.parse_stage_evidence(
        path.read_text(encoding="utf-8")
    )

    assert not check_training_stage_evidence.is_bounded_production_checkpoint_smoke(
        evidence["S3"], evidence["S5"], "layout-dm", tmp_path
    )


def test_checkpoint_smoke_config_must_match_launch_manifest(tmp_path: Path) -> None:
    table = complete_stage_evidence_table()
    write_training_md(
        tmp_path,
        "layout-dm",
        f"# Training\n\n## Reproduction Results\n\nS5 is reproduced.\n{table}",
    )
    manifest = tmp_path / ".cache" / "pkg" / "full-run" / "manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        '{"config":"models/layout-dm/configs/training/other.yaml"}\n',
        encoding="utf-8",
    )

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS3\t"
        + check_training_stage_evidence.CHECKPOINT_SMOKE_VIOLATION
    }


def test_new_s5_record_passes_with_production_checkpoint_smoke(tmp_path: Path) -> None:
    write_training_md(
        tmp_path,
        "layout-dm",
        f"""
# Training

## Reproduction Results

Package training reproduction is achieved with training-seed n=3.

{complete_stage_evidence_table()}
""",
    )
    manifest = tmp_path / ".cache" / "pkg" / "full-run" / "manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        '{"config":"models/layout-dm/configs/training/full.yaml"}\n',
        encoding="utf-8",
    )

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == set()


def test_new_s5_record_accepts_shipped_source_in_manifest_config(
    tmp_path: Path,
) -> None:
    write_training_md(
        tmp_path,
        "layout-dm",
        f"""
# Training

## Reproduction Results

Package training reproduction is achieved with training-seed n=3.

{complete_stage_evidence_table()}
""",
    )
    manifest = tmp_path / ".cache" / "pkg" / "full-run" / "manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        '{"config":{"shipped_source":"models/layout-dm/configs/training/full.yaml"}}\n',
        encoding="utf-8",
    )

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == set()


def test_repository_training_evidence_includes_layoutganpp_s5_smokes() -> None:
    root = Path(__file__).resolve().parents[1]
    assert (
        check_training_stage_evidence.check_training_stage_evidence(
            root, check_training_stage_evidence.BASELINE_PATH
        )
        == 0
    )
    layoutganpp_training = (root / "models" / "layoutganpp" / "TRAINING.md").read_text(
        encoding="utf-8"
    )
    assert check_training_stage_evidence.has_s5_claim(layoutganpp_training)
    assert check_training_stage_evidence.checkpoint_gate_entries(root) == set()
