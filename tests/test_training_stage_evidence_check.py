from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import ModuleType

import pytest
import yaml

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


def complete_training_evidence_yaml(package: str = "pkg") -> str:
    return f"""schema_version: 1
package: {package}
scopes:
  - dataset: rico
    training_seeds: [0, 1, 2]
    full_run_config: models/{package}/configs/training/full.yaml
    stages:
      S0:
        status: complete
        command: uv run --package {package} --extra training traingen fit --config models/{package}/configs/training/full.yaml
        result: Static configuration and initialization passed.
        artifact_paths: [models/{package}/REPRODUCING.md]
      S1:
        status: complete
        command: uv run --package {package} --extra training traingen fit --config models/{package}/configs/training/full.yaml
        result: Fixed-batch outputs and losses passed.
        artifact_paths: [models/{package}/REPRODUCING.md]
      S2:
        status: complete
        command: uv run --package {package} --extra training traingen fit --config models/{package}/configs/training/full.yaml
        result: Gradients and optimizer state passed.
        artifact_paths: [models/{package}/REPRODUCING.md]
      S3:
        status: complete
        command: uv run --package {package} --extra training traingen fit --config models/{package}/configs/training/full.yaml
        result: Multi-batch deterministic checks passed.
        artifact_paths: [models/{package}/REPRODUCING.md]
        checkpoint_smoke:
          environment:
            CUDA_VISIBLE_DEVICES: ""
          argv:
            - uv
            - run
            - --package
            - {package}
            - --extra
            - training
            - traingen
            - fit
            - --config
            - models/{package}/configs/training/full.yaml
            - --trainer.max_epochs=1
            - --trainer.limit_train_batches=2
            - --trainer.limit_val_batches=2
        checkpoint_path: .cache/{package}/s3/checkpoints/best.ckpt
        checkpoint_sha256: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
      S4:
        status: complete
        command: uv run --package {package} --extra training traingen fit --config models/{package}/configs/training/full.yaml
        result: Production loader replay matched the train, validation, and test streams.
        artifact_paths: [models/{package}/REPRODUCING.md]
      S5:
        status: complete
        command: uv run --package {package} --extra training traingen fit --config models/{package}/configs/training/full.yaml
        result: Three primary metrics passed.
        artifact_paths: []
        manifest: models/{package}/tests/metadata/full-run/manifest.json
        evaluation_path_parity: .cache/{package}/full-run/evaluation-path-parity.json
"""


def complete_training_evidence(
    package: str,
) -> check_training_stage_evidence.TrainingEvidence:
    return check_training_stage_evidence.TrainingEvidence.model_validate(
        yaml.safe_load(complete_training_evidence_yaml(package))
    )


def pending_s5_scope(
    evidence: check_training_stage_evidence.EvidenceScope,
) -> check_training_stage_evidence.EvidenceScope:
    stages = dict(evidence.stages)
    stages["S5"] = stages["S5"].model_copy(
        update={
            "status": "pending",
            "command": "pending",
            "result": "pending",
            "artifact_paths": [],
            "manifest": None,
            "evaluation_path_parity": None,
        }
    )
    return evidence.model_copy(
        update={
            "dataset": "rico-pending",
            "training_seeds": [],
            "stages": stages,
        }
    )


def test_pending_s5_allows_empty_seeds_after_completed_prior_stages() -> None:
    evidence_data = yaml.safe_load(complete_training_evidence_yaml())
    scope = evidence_data["scopes"][0]
    scope["training_seeds"] = []
    stage_s5 = scope["stages"]["S5"]
    stage_s5.update(
        status="pending",
        command="pending",
        result="Training seeds are not recorded.",
        artifact_paths=[],
    )
    stage_s5.pop("manifest")
    stage_s5.pop("evaluation_path_parity")

    evidence = check_training_stage_evidence.TrainingEvidence.model_validate(
        evidence_data
    )

    assert evidence.scopes[0].training_seeds == []
    assert evidence.scopes[0].stages["S0"].status == "complete"
    assert evidence.scopes[0].stages["S4"].status == "complete"
    assert evidence.scopes[0].stages["S5"].status == "pending"


def test_in_progress_s5_requires_recorded_training_seeds() -> None:
    evidence_data = yaml.safe_load(complete_training_evidence_yaml())
    evidence_data["scopes"][0]["training_seeds"] = []
    evidence_data["scopes"][0]["stages"]["S5"]["status"] = "in-progress"

    with pytest.raises(
        ValueError, match="empty training seeds are valid only for pending work"
    ):
        check_training_stage_evidence.TrainingEvidence.model_validate(evidence_data)


def test_complete_s5_requires_recorded_training_seeds() -> None:
    evidence_data = yaml.safe_load(complete_training_evidence_yaml())
    evidence_data["scopes"][0]["training_seeds"] = []

    with pytest.raises(
        ValueError, match="complete S5 evidence requires recorded training seeds"
    ):
        check_training_stage_evidence.TrainingEvidence.model_validate(evidence_data)


def write_typed_training_md(
    root: Path,
    package: str,
    evidence: check_training_stage_evidence.TrainingEvidence,
) -> Path:
    evidence_path = root / "models" / package / "training-evidence.yaml"
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    generated_regions = "\n\n".join(
        f"{check_training_stage_evidence.GENERATED_START}\n{table}\n"
        f"{check_training_stage_evidence.GENERATED_END}"
        for table in check_training_stage_evidence.evidence_tables(evidence)
    )
    training_md = write_training_md(
        root,
        package,
        "# Training\n\n"
        "## Reproduction Results\n\n"
        "Package training reproduction is achieved with training-seed n=3.\n\n"
        "## Stage Evidence\n\n"
        f"{generated_regions}\n",
    )
    evidence_path.write_text(
        yaml.safe_dump(evidence.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    return training_md


def replace_generated_stage_artifact(
    training_md: Path,
    stage: str,
    artifact: str,
) -> None:
    lines = training_md.read_text(encoding="utf-8").splitlines()
    start = lines.index(check_training_stage_evidence.GENERATED_START)
    end = lines.index(check_training_stage_evidence.GENERATED_END, start + 1)
    row_index = next(
        index
        for index in range(start + 1, end)
        if lines[index].split("|")[1].strip() == stage
    )
    cells = lines[row_index].split("|")
    cells[6] = f" {artifact} "
    lines[row_index] = "|".join(cells)
    training_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def remove_generated_stage_row(training_md: Path, stage: str) -> None:
    lines = training_md.read_text(encoding="utf-8").splitlines()
    start = lines.index(check_training_stage_evidence.GENERATED_START)
    end = lines.index(check_training_stage_evidence.GENERATED_END, start + 1)
    row_index = next(
        index
        for index in range(start + 1, end)
        if lines[index].split("|")[1].strip() == stage
    )
    del lines[row_index]
    training_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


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

| Stage | Command | Checkpoint Smoke Command | Full-run Config | Artifact | Result{checkpoint_headers}
| --- | --- | --- | --- | --- | ---{(" | --- | --- |" if checkpoint_fields else "")}
| S0 | `uv run pytest s0` | not required | not required | `.cache/pkg/s0.json` | Static config parity passed.{(" | — | — |" if checkpoint_fields else "")}
| S1 | `uv run pytest s1` | not required | not required | `.cache/pkg/s1.json` | Fixed-batch trace parity passed.{(" | — | — |" if checkpoint_fields else "")}
| S2 | `uv run pytest s2` | not required | not required | `.cache/pkg/s2.json` | One optimizer step parity passed.{(" | — | — |" if checkpoint_fields else "")}
| S3 | `uv run pytest s3-trajectory` | `uv run --package pkg --extra training traingen fit --config models/pkg/configs/training/full.yaml --trainer.max_epochs=1 --trainer.limit_train_batches=2 --trainer.limit_val_batches=2` | not required | `.cache/pkg/s3/metrics.csv` | Multi-batch deterministic run passed.{checkpoint_values}
| S4 | `uv run pytest s4` | not required | not required | `.cache/pkg/s4/stream.jsonl` | Loader stream parity passed.{(" | — | — |" if checkpoint_fields else "")}
| S5 | `uv run train full` | not required | `models/pkg/configs/training/full.yaml` | `.cache/pkg/full-run/manifest.json; evaluation-path-parity: .cache/pkg/full-run/evaluation-path-parity.json` | training-seed n=3 accepted.{(" | — | — |" if checkpoint_fields else "")}
"""


def test_parse_legacy_stage_evidence_ignores_fenced_heading_and_table() -> None:
    sections = check_training_stage_evidence.parse_legacy_stage_evidence_sections(
        "```markdown\n## Stage Evidence\n| Stage | Command | Artifact | Result |\n"
        "| --- | --- | --- | --- |\n| S0 | placeholder | placeholder | placeholder |\n```\n"
        + complete_stage_evidence_table()
    )
    assert len(sections) == 1
    rows, duplicates = sections[0][1], sections[0][2]
    assert sorted(rows) == ["S0", "S1", "S2", "S3", "S4", "S5"]
    assert rows["S0"].is_complete
    assert rows["S0"].command == "`uv run pytest s0`"
    assert duplicates == set()


def test_markdown_cell_preserves_prose_backticks_and_escapes_pipes() -> None:
    assert (
        check_training_stage_evidence._markdown_cell(" literal `code` | value\n next ")
        == "literal `code` \\| value next"
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("inside `` run | path", "```inside `` run \\| path```"),
        ("`starts", "`` `starts ``"),
        ("ends`", "`` ends` ``"),
        ("`both`", "`` `both` ``"),
    ],
)
def test_markdown_cell_renders_code_spans_with_safe_delimiters(
    value: str,
    expected: str,
) -> None:
    assert check_training_stage_evidence._markdown_cell(value, code=True) == expected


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


def complete_training_evidence_without_checkpoint_smoke(
    package: str,
) -> check_training_stage_evidence.TrainingEvidence:
    evidence = complete_training_evidence(package)
    scope = evidence.scopes[0]
    stages = dict(scope.stages)
    stages["S3"] = stages["S3"].model_copy(update={"checkpoint_smoke": None})
    return evidence.model_copy(
        update={"scopes": [scope.model_copy(update={"stages": stages})]}
    )


def write_typed_pre_rule_full_run_checkpoint_evidence(
    root: Path,
    package: str,
    launched_at: str,
    checkpoint_path: str = ".cache/pkg/full-run/checkpoints/best.ckpt",
) -> Path:
    evidence = complete_training_evidence_without_checkpoint_smoke(package)
    scope = evidence.scopes[0]
    stages = dict(scope.stages)
    stages["S3"] = stages["S3"].model_copy(
        update={
            "result": f"Full-run top-k checkpoint saved training step=12; manifest launched_at={launched_at}",
            "checkpoint_path": checkpoint_path,
            "checkpoint_sha256": "a" * 64,
        }
    )
    stages["S5"] = stages["S5"].model_copy(
        update={
            "result": f"manifest launched_at={launched_at}; source_commit=0000000000000000000000000000000000000000; Three primary metrics passed.",
            "manifest": ".cache/pkg/full-run/manifest.json",
        }
    )
    evidence = evidence.model_copy(
        update={"scopes": [scope.model_copy(update={"stages": stages})]}
    )
    path = write_typed_training_md(root, package, evidence)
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
    stages["S5"] = stages["S5"].model_copy(
        update={
            "result": f"manifest launched_at={launched_at}; source_commit={source_commit}; Three primary metrics passed."
        }
    )
    evidence = evidence.model_copy(
        update={"scopes": [scope.model_copy(update={"stages": stages})]}
    )
    write_typed_training_md(root, package, evidence)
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


def replace_generated_stage_cell(
    training_md: Path,
    stage: str,
    column: int,
    value: str,
) -> None:
    lines = training_md.read_text(encoding="utf-8").splitlines()
    start = lines.index(check_training_stage_evidence.GENERATED_START)
    end = lines.index(check_training_stage_evidence.GENERATED_END, start + 1)
    row_index = next(
        index
        for index in range(start + 1, end)
        if lines[index].split("|")[1].strip() == stage
    )
    cells = lines[row_index].split("|")
    cells[column] = f" {value} "
    lines[row_index] = "|".join(cells)
    training_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_s5_claim_checks_multiple_exact_stage_evidence_sections(tmp_path: Path) -> None:
    evidence = complete_training_evidence("layout-dm")
    first_scope, second_scope = (
        evidence.scopes[0],
        evidence.scopes[0].model_copy(deep=True),
    )
    second_scope = second_scope.model_copy(update={"dataset": "publaynet"})
    evidence = evidence.model_copy(update={"scopes": [first_scope, second_scope]})
    write_typed_training_md(tmp_path, "layout-dm", evidence)
    assert check_training_stage_evidence.current_entries(tmp_path) == set()

    second_stages = dict(second_scope.stages)
    second_stages["S4"] = second_stages["S4"].model_copy(
        update={"status": "in-progress", "result": "TODO"}
    )
    second_stages["S5"] = second_stages["S5"].model_copy(
        update={"status": "in-progress"}
    )
    second_scope = second_scope.model_copy(update={"stages": second_stages})
    evidence = evidence.model_copy(update={"scopes": [first_scope, second_scope]})
    write_typed_training_md(tmp_path, "layout-dm", evidence)

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS4\tstage evidence row has a placeholder command, artifact, or result"
    }


def test_s5_claim_checks_multiple_tables_under_one_stage_evidence_heading(
    tmp_path: Path,
) -> None:
    evidence = complete_training_evidence("layout-dm")
    first_scope, second_scope = (
        evidence.scopes[0],
        evidence.scopes[0].model_copy(deep=True),
    )
    second_stages = dict(second_scope.stages)
    second_stages["S3"] = second_stages["S3"].model_copy(
        update={"status": "in-progress", "result": "TODO"}
    )
    second_stages["S5"] = second_stages["S5"].model_copy(
        update={"status": "in-progress"}
    )
    second_scope = second_scope.model_copy(
        update={"condition": "second", "stages": second_stages}
    )
    evidence = evidence.model_copy(update={"scopes": [first_scope, second_scope]})
    write_typed_training_md(tmp_path, "layout-dm", evidence)

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS3\tstage evidence row has a placeholder command, artifact, or result"
    }


def test_partial_ralf_scopes_render_and_check_without_index(tmp_path: Path) -> None:
    evidence = complete_training_evidence("ralf")
    scope_ids = (("cgl", "unconditional"), ("cgl", "label"))
    scopes = [
        evidence.scopes[0].model_copy(
            update={"dataset": dataset, "condition": condition}
        )
        for dataset, condition in scope_ids
    ]
    evidence = evidence.model_copy(update={"scopes": scopes})
    training_md = write_typed_training_md(tmp_path, "ralf", evidence)

    regions, _prose, marker_errors = check_training_stage_evidence.generated_regions(
        training_md.read_text(encoding="utf-8")
    )
    assert not marker_errors
    assert len(regions) == len(scope_ids)
    assert all("| Dataset | Condition |" not in region for region in regions)
    assert check_training_stage_evidence.current_entries(tmp_path) == set()


def test_complete_ralf_scopes_render_and_check_with_index(tmp_path: Path) -> None:
    evidence = complete_training_evidence("ralf")
    scope_ids = tuple(
        (dataset, condition)
        for dataset in ("cgl", "pku")
        for condition in (
            "unconditional",
            "label",
            "label-size",
            "completion",
            "refinement",
            "relation",
        )
    )
    scopes = [
        evidence.scopes[0].model_copy(
            update={"dataset": dataset, "condition": condition}
        )
        for dataset, condition in scope_ids
    ]
    evidence = evidence.model_copy(update={"scopes": scopes})
    training_md = write_typed_training_md(tmp_path, "ralf", evidence)
    regions, _prose, marker_errors = check_training_stage_evidence.generated_regions(
        training_md.read_text(encoding="utf-8")
    )

    assert not marker_errors
    assert len(regions) == 13
    indexed_scope_ids = [
        tuple(cell.strip() for cell in row.strip().strip("|").split("|")[:2])
        for row in regions[0].splitlines()[2:]
    ]
    assert indexed_scope_ids == list(scope_ids)
    assert check_training_stage_evidence.current_entries(tmp_path) == set()

    text = training_md.read_text(encoding="utf-8")
    start = text.index(check_training_stage_evidence.GENERATED_START)
    end = text.index(check_training_stage_evidence.GENERATED_END, start) + len(
        check_training_stage_evidence.GENERATED_END
    )
    training_md.write_text(text[:start] + text[end:], encoding="utf-8")
    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/ralf/TRAINING.md\t*\tgenerated Stage Evidence regions do not match YAML records"
    }


def test_extra_ralf_scope_does_not_render_index(tmp_path: Path) -> None:
    evidence = complete_training_evidence("ralf")
    scope_ids = tuple(
        (dataset, condition)
        for dataset in ("cgl", "pku")
        for condition in (
            "unconditional",
            "label",
            "label-size",
            "completion",
            "refinement",
            "relation",
        )
    ) + (("pku", "extra"),)
    scopes = [
        evidence.scopes[0].model_copy(
            update={"dataset": dataset, "condition": condition}
        )
        for dataset, condition in scope_ids
    ]
    evidence = evidence.model_copy(update={"scopes": scopes})
    training_md = write_typed_training_md(tmp_path, "ralf", evidence)

    regions, _prose, marker_errors = check_training_stage_evidence.generated_regions(
        training_md.read_text(encoding="utf-8")
    )
    assert not marker_errors
    assert len(regions) == len(scope_ids)
    assert all("| Dataset | Condition |" not in region for region in regions)
    assert check_training_stage_evidence.current_entries(tmp_path) == set()


def test_stage_evidence_accepts_quoted_compound_artifact_cells() -> None:
    evidence = complete_training_evidence("pkg")
    scope = evidence.scopes[0]
    stages = dict(scope.stages)
    stages["S0"] = stages["S0"].model_copy(
        update={
            "artifact_paths": [
                ".cache/pkg/s0.json",
                "models/pkg/tests/test_parity.py",
            ]
        }
    )
    evidence = evidence.model_copy(
        update={"scopes": [scope.model_copy(update={"stages": stages})]}
    )
    s5 = evidence.scopes[0].stages["S5"]
    rendered = check_training_stage_evidence.render_stage_evidence_table(
        evidence.scopes[0]
    )

    assert evidence.scopes[0].stages["S0"].artifact_paths == [
        ".cache/pkg/s0.json",
        "models/pkg/tests/test_parity.py",
    ]
    assert all(
        check_training_stage_evidence.is_typed_artifact_path(path)
        for path in evidence.scopes[0].stages["S0"].artifact_paths
    )
    assert s5.manifest == "models/pkg/tests/metadata/full-run/manifest.json"
    assert (
        s5.evaluation_path_parity == ".cache/pkg/full-run/evaluation-path-parity.json"
    )
    assert not check_training_stage_evidence.is_typed_artifact_path(
        "`.cache/pkg/s0.json` trailing"
    )
    assert "`.cache/pkg/s0.json`; `models/pkg/tests/test_parity.py`" in rendered
    assert "`models/pkg/tests/metadata/full-run/manifest.json`" in rendered
    assert (
        "evaluation-path-parity: `.cache/pkg/full-run/evaluation-path-parity.json`"
        in rendered
    )


def test_checkpoint_smoke_quotes_environment_values_inside_assignments() -> None:
    evidence = complete_training_evidence("pkg")
    scope = evidence.scopes[0]
    stages = dict(scope.stages)
    s3 = stages["S3"]
    assert s3.checkpoint_smoke is not None
    smoke = s3.checkpoint_smoke.model_copy(
        update={
            "environment": {
                "PATH": "<audit venv>/bin:$PATH",
                "CUDA_VISIBLE_DEVICES": "<gpu-index>",
                "SHELL_TEXT": "$(touch /tmp/pwned)",
                "DOUBLE_DOLLAR": "$$NAME",
            }
        }
    )
    stages["S3"] = s3.model_copy(update={"checkpoint_smoke": smoke})
    scope = scope.model_copy(update={"stages": stages})

    rendered = check_training_stage_evidence.render_stage_evidence_table(scope)

    assert 'PATH="<audit venv>/bin:$PATH"' in rendered
    assert "CUDA_VISIBLE_DEVICES='<gpu-index>'" in rendered
    assert 'SHELL_TEXT="\\$(touch /tmp/pwned)"' in rendered
    assert 'DOUBLE_DOLLAR="\\$\\$NAME"' in rendered
    assert "'PATH=<audit venv>/bin:$PATH'" not in rendered
    assert "'CUDA_VISIBLE_DEVICES=<gpu-index>'" not in rendered


def test_checkpoint_smoke_rejects_shell_syntax_in_environment_key() -> None:
    evidence = complete_training_evidence("pkg")
    checkpoint_smoke = evidence.scopes[0].stages["S3"].checkpoint_smoke
    assert checkpoint_smoke is not None

    with pytest.raises(
        ValueError, match="checkpoint smoke environment keys must be shell identifiers"
    ):
        check_training_stage_evidence.CheckpointSmoke(
            environment={"X=1; touch /tmp/pwned #": "value"},
            argv=checkpoint_smoke.argv,
        )


@pytest.mark.parametrize(
    ("manifest", "evaluation_path_parity"),
    [
        ("placeholder", ".cache/pkg/full-run/evaluation-path-parity.json"),
        (".cache/pkg/full-run/manifest.json", "placeholder"),
        (".cache/pkg/full-run/manifest.json", ""),
    ],
)
def test_s5_artifact_rejects_invalid_compound_components(
    manifest: str,
    evaluation_path_parity: str,
) -> None:
    assert not check_training_stage_evidence.s5_artifact_paths_are_valid(
        manifest,
        evaluation_path_parity,
    )


def test_s5_manifest_artifact_passes(tmp_path: Path) -> None:
    write_typed_training_md(
        tmp_path, "layout-dm", complete_training_evidence("layout-dm")
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == set()

    path = tmp_path / "models" / "layout-dm" / "training-evidence.yaml"
    path.write_text(path.read_text().replace("manifest.json", "notmanifest.json"))
    entry = next(iter(check_training_stage_evidence.current_entries(tmp_path)))
    assert "S5 manifest must be a repository-relative manifest.json" in entry


def test_s5_valid_command_and_artifact_reject_placeholder_result(
    tmp_path: Path,
) -> None:
    evidence = complete_training_evidence("layout-dm")
    scope = evidence.scopes[0]
    stages = dict(scope.stages)
    stages["S5"] = stages["S5"].model_copy(
        update={"status": "in-progress", "result": "<result>"}
    )
    evidence = evidence.model_copy(
        update={"scopes": [scope.model_copy(update={"stages": stages})]}
    )
    write_typed_training_md(tmp_path, "layout-dm", evidence)

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS5\tstage evidence row has a placeholder command, artifact, or result"
    }


def test_s5_valid_artifact_still_checks_placeholder_cells(tmp_path: Path) -> None:
    evidence = complete_training_evidence("layout-dm")
    scope = evidence.scopes[0]
    stages = dict(scope.stages)
    stages["S5"] = stages["S5"].model_copy(
        update={
            "status": "in-progress",
            "command": "<command>",
            "result": "<result>",
        }
    )
    evidence = evidence.model_copy(
        update={"scopes": [scope.model_copy(update={"stages": stages})]}
    )
    write_typed_training_md(tmp_path, "layout-dm", evidence)

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS5\tstage evidence row has a placeholder command, artifact, or result"
    }


def test_s5_claim_without_evaluation_path_parity_artifact_fails(
    tmp_path: Path,
) -> None:
    evidence = complete_training_evidence("layout-dm")
    scope = evidence.scopes[0]
    stages = dict(scope.stages)
    stages["S5"] = stages["S5"].model_copy(
        update={"status": "in-progress", "evaluation_path_parity": None}
    )
    evidence = evidence.model_copy(
        update={"scopes": [scope.model_copy(update={"stages": stages})]}
    )
    write_typed_training_md(tmp_path, "layout-dm", evidence)

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS5\tS5 artifact must include an evaluation-path parity artifact reference"
    }


def test_s5_marker_without_path_fails_as_missing_reference(tmp_path: Path) -> None:
    evidence = complete_training_evidence("layout-dm")
    scope = evidence.scopes[0]
    stages = dict(scope.stages)
    stages["S5"] = stages["S5"].model_copy(
        update={"status": "in-progress", "evaluation_path_parity": None}
    )
    evidence = evidence.model_copy(
        update={"scopes": [scope.model_copy(update={"stages": stages})]}
    )
    write_typed_training_md(tmp_path, "layout-dm", evidence)

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS5\tS5 artifact must include an evaluation-path parity artifact reference"
    }


def test_s5_reversed_artifact_order_and_part_quotes_pass() -> None:
    assert check_training_stage_evidence.parse_s5_artifact_paths(
        "`evaluation-path-parity: x.json`; `manifest.json`"
    ) == ("manifest.json", "x.json")
    assert check_training_stage_evidence.s5_artifact_paths_are_valid(
        ".cache/pkg/full-run/manifest.json",
        ".cache/pkg/full-run/evaluation-path-parity.json",
    )


def test_s5_parity_reference_in_s4_does_not_satisfy_s5(tmp_path: Path) -> None:
    evidence = complete_training_evidence("layout-dm")
    scope = evidence.scopes[0]
    stages = dict(scope.stages)
    stages["S4"] = stages["S4"].model_copy(
        update={
            "artifact_paths": [
                *stages["S4"].artifact_paths,
                ".cache/pkg/s4/parity.json",
            ]
        }
    )
    stages["S5"] = stages["S5"].model_copy(
        update={"status": "in-progress", "evaluation_path_parity": None}
    )
    evidence = evidence.model_copy(
        update={"scopes": [scope.model_copy(update={"stages": stages})]}
    )
    write_typed_training_md(tmp_path, "layout-dm", evidence)

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS5\tS5 artifact must include an evaluation-path parity artifact reference"
    }


@pytest.mark.parametrize(
    "manifest",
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
    manifest: str,
) -> None:
    assert not check_training_stage_evidence.s5_artifact_paths_are_valid(
        manifest,
        ".cache/pkg/full-run/evaluation-path-parity.json",
    )


def test_s5_artifact_rejects_same_manifest_and_parity_path() -> None:
    assert not check_training_stage_evidence.s5_artifact_paths_are_valid(
        ".cache/pkg/full-run/manifest.json",
        ".cache/pkg/full-run/manifest.json",
    )


@pytest.mark.parametrize(
    "artifact",
    ["pending", "<repo/cache-relative path or project issue/PR URL>"],
)
def test_s5_placeholder_artifact_uses_placeholder_violation(
    tmp_path: Path,
    artifact: str,
) -> None:
    evidence = complete_training_evidence("layout-dm")
    scope = evidence.scopes[0]
    stages = dict(scope.stages)
    stages["S5"] = stages["S5"].model_copy(
        update={
            "status": "in-progress",
            "manifest": None,
            "evaluation_path_parity": None,
        }
    )
    evidence = evidence.model_copy(
        update={"scopes": [scope.model_copy(update={"stages": stages})]}
    )
    training_md = write_typed_training_md(tmp_path, "layout-dm", evidence)
    if artifact != "pending":
        replace_generated_stage_artifact(training_md, "S5", artifact)

    expected = {
        "models/layout-dm/TRAINING.md\tS5\tstage evidence row has a placeholder command, artifact, or result"
    }
    if artifact != "pending":
        expected.add(
            "models/layout-dm/TRAINING.md\t*\tgenerated Stage Evidence table is out of sync with YAML"
        )
    assert check_training_stage_evidence.current_entries(tmp_path) == expected


def test_s5_row_missing_uses_complete_row_violation(tmp_path: Path) -> None:
    evidence = complete_training_evidence("layout-dm")
    training_md = write_typed_training_md(tmp_path, "layout-dm", evidence)
    remove_generated_stage_row(training_md, "S5")

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\t*\tgenerated Stage Evidence table is out of sync with YAML",
        "models/layout-dm/TRAINING.md\tS5\tS5 result claim requires a complete evidence row for this stage",
    }


def test_non_s5_artifact_rules_are_unchanged(tmp_path: Path) -> None:
    evidence = complete_training_evidence("layout-dm")
    scope = evidence.scopes[0]
    stages = dict(scope.stages)
    stages["S4"] = stages["S4"].model_copy(
        update={
            "artifact_paths": [
                "https://github.com/creative-graphic-design/design-generators/issues/149#issuecomment-1"
            ]
        }
    )
    evidence = evidence.model_copy(
        update={"scopes": [scope.model_copy(update={"stages": stages})]}
    )
    write_typed_training_md(tmp_path, "layout-dm", evidence)

    assert check_training_stage_evidence.current_entries(tmp_path) == set()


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


def test_s5_claim_with_complete_stage_evidence_passes(tmp_path: Path) -> None:
    write_typed_training_md(
        tmp_path,
        "layout-dm",
        complete_training_evidence("layout-dm"),
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == set()


@pytest.mark.parametrize("missing_stage", ("S0", "S1", "S2", "S3", "S4"))
def test_s5_claim_missing_prior_stage_rows_fails(
    tmp_path: Path, missing_stage: str
) -> None:
    write_typed_training_md(
        tmp_path,
        "layout-dm",
        complete_training_evidence("layout-dm"),
    )
    evidence_path = tmp_path / "models" / "layout-dm" / "training-evidence.yaml"
    document = yaml.safe_load(evidence_path.read_text(encoding="utf-8"))
    del document["scopes"][0]["stages"][missing_stage]
    evidence_path.write_text(
        yaml.safe_dump(document, sort_keys=False), encoding="utf-8"
    )

    entries = check_training_stage_evidence.current_entries(tmp_path)

    assert len(entries) == 1
    assert f"missing or incomplete: {missing_stage}" in next(iter(entries))


def test_s5_claim_with_prose_only_evidence_cells_fails(tmp_path: Path) -> None:
    write_typed_training_md(
        tmp_path,
        "layout-dm",
        complete_training_evidence("layout-dm"),
    )
    evidence_path = tmp_path / "models" / "layout-dm" / "training-evidence.yaml"
    document = yaml.safe_load(evidence_path.read_text(encoding="utf-8"))
    document["scopes"][0]["stages"]["S0"]["artifact_paths"] = ["passed manually"]
    evidence_path.write_text(
        yaml.safe_dump(document, sort_keys=False), encoding="utf-8"
    )

    entries = check_training_stage_evidence.current_entries(tmp_path)

    assert len(entries) == 1
    assert any(
        "stage evidence contains an invalid artifact path" in entry for entry in entries
    )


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


def test_duplicate_stage_rows_are_violations(tmp_path: Path) -> None:
    write_typed_training_md(
        tmp_path,
        "layout-dm",
        complete_training_evidence("layout-dm"),
    )
    evidence_path = tmp_path / "models" / "layout-dm" / "training-evidence.yaml"
    evidence_text = evidence_path.read_text(encoding="utf-8")
    first_stage = evidence_text.split("    S0:\n", maxsplit=1)[1].split(
        "    S1:\n", maxsplit=1
    )[0]
    evidence_path.write_text(
        evidence_text.replace("    S1:\n", f"    S0:\n{first_stage}    S1:\n", 1),
        encoding="utf-8",
    )

    entries = check_training_stage_evidence.current_entries(tmp_path)

    assert len(entries) == 1
    assert any("duplicate YAML mapping key: S0" in entry for entry in entries)


def test_malformed_training_evidence_yaml_is_reported(tmp_path: Path) -> None:
    write_typed_training_md(
        tmp_path,
        "layout-dm",
        complete_training_evidence("layout-dm"),
    )
    evidence_path = tmp_path / "models" / "layout-dm" / "training-evidence.yaml"
    evidence_path.write_text("scopes: [", encoding="utf-8")

    entries = check_training_stage_evidence.current_entries(tmp_path)

    assert len(entries) == 1
    assert any("invalid training evidence YAML:" in entry for entry in entries)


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


def test_check_fails_on_unexpected_and_stale_baseline_entries(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_typed_training_md(
        tmp_path,
        "layout-dm",
        complete_training_evidence("layout-dm"),
    )
    evidence_path = tmp_path / "models" / "layout-dm" / "training-evidence.yaml"
    document = yaml.safe_load(evidence_path.read_text(encoding="utf-8"))
    document["scopes"][0]["stages"]["S0"]["artifact_paths"] = ["passed manually"]
    evidence_path.write_text(
        yaml.safe_dump(document, sort_keys=False), encoding="utf-8"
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
    write_typed_training_md(
        tmp_path,
        "layout-flow",
        complete_training_evidence("layout-flow"),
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
    write_typed_training_md(
        tmp_path,
        "layout-flow",
        complete_training_evidence("layout-flow"),
    )
    evidence_path = tmp_path / "models" / "layout-flow" / "training-evidence.yaml"
    document = yaml.safe_load(evidence_path.read_text(encoding="utf-8"))
    s5 = document["scopes"][0]["stages"]["S5"]
    s5["status"] = "in-progress"
    s5["artifact_paths"] = ["models/layout-flow/REPRODUCING.md"]
    del s5["evaluation_path_parity"]
    del s5["manifest"]
    evidence_path.write_text(
        yaml.safe_dump(document, sort_keys=False), encoding="utf-8"
    )
    evidence = check_training_stage_evidence.TrainingEvidence.model_validate(document)
    write_typed_training_md(tmp_path, "layout-flow", evidence)
    baseline = tmp_path / "baseline.txt"
    entries = check_training_stage_evidence.current_entries(tmp_path)
    assert entries == {
        "models/layout-flow/TRAINING.md\tS5\t"
        "S5 artifact must include an evaluation-path parity artifact reference"
    }
    baselines.write_entry_baseline(baseline, entries)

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
        f"{relative_path}\t{check_training_stage_evidence.s5_yaml_record_signature(path, text, root)}\n",
        encoding="utf-8",
    )


def test_s5_signature_ignores_generated_table_changes(tmp_path: Path) -> None:
    path = write_typed_training_md(
        tmp_path, "layout-dm", complete_training_evidence("layout-dm")
    )
    text = path.read_text(encoding="utf-8")
    signature = check_training_stage_evidence.s5_yaml_record_signature(
        path, text, tmp_path
    )

    replace_generated_stage_artifact(path, "S5", ".cache/layout-dm/changed.json")

    assert (
        check_training_stage_evidence.s5_yaml_record_signature(
            path, path.read_text(encoding="utf-8"), tmp_path
        )
        == signature
    )


def test_s5_signature_changes_when_yaml_record_changes(tmp_path: Path) -> None:
    path = write_typed_training_md(
        tmp_path, "layout-dm", complete_training_evidence("layout-dm")
    )
    text = path.read_text(encoding="utf-8")
    signature = check_training_stage_evidence.s5_yaml_record_signature(
        path, text, tmp_path
    )
    evidence_path = path.parent / "training-evidence.yaml"
    evidence_data = yaml.safe_load(evidence_path.read_text(encoding="utf-8"))
    evidence_data["scopes"][0]["stages"]["S5"]["result"] = (
        "Updated primary metrics pass."
    )
    evidence_path.write_text(
        yaml.safe_dump(evidence_data, sort_keys=False), encoding="utf-8"
    )

    assert (
        check_training_stage_evidence.s5_yaml_record_signature(
            path, path.read_text(encoding="utf-8"), tmp_path
        )
        != signature
    )


def test_s5_signature_changes_when_external_claim_prose_changes(tmp_path: Path) -> None:
    path = write_typed_training_md(
        tmp_path, "layout-dm", complete_training_evidence("layout-dm")
    )
    text = path.read_text(encoding="utf-8")
    signature = check_training_stage_evidence.s5_yaml_record_signature(
        path, text, tmp_path
    )
    path.write_text(
        text.replace(
            "achieved with training-seed n=3",
            "achieved with matched training-seed n=3",
        ),
        encoding="utf-8",
    )

    assert (
        check_training_stage_evidence.s5_yaml_record_signature(
            path, path.read_text(encoding="utf-8"), tmp_path
        )
        != signature
    )


def test_checkpoint_gate_requires_yaml_signature_after_refresh(
    tmp_path: Path,
) -> None:
    path = write_typed_training_md(
        tmp_path,
        "layout-dm",
        complete_training_evidence_without_checkpoint_smoke("layout-dm"),
    )
    text = path.read_text(encoding="utf-8")
    baseline = (
        tmp_path / check_training_stage_evidence.CHECKPOINT_GATE_BASELINE_RELATIVE_PATH
    )
    baseline.parent.mkdir(parents=True, exist_ok=True)
    baseline.write_text("models/layout-dm/TRAINING.md\tlegacy-hash\n", encoding="utf-8")

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS3\t"
        + check_training_stage_evidence.CHECKPOINT_SMOKE_VIOLATION
    }

    check_training_stage_evidence.refresh_checkpoint_baseline_entry(
        tmp_path, "models/layout-dm/TRAINING.md"
    )

    yaml_signature = check_training_stage_evidence.s5_yaml_record_signature(
        path, text, tmp_path
    )
    assert baseline.read_text(encoding="utf-8").splitlines() == [
        f"models/layout-dm/TRAINING.md\t{yaml_signature}"
    ]
    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == set()

    evidence_path = path.parent / "training-evidence.yaml"
    evidence_data = yaml.safe_load(evidence_path.read_text(encoding="utf-8"))
    evidence_data["scopes"][0]["stages"]["S5"]["result"] = (
        "Changed S5 record invalidates the refreshed entry."
    )
    evidence_path.write_text(
        yaml.safe_dump(evidence_data, sort_keys=False), encoding="utf-8"
    )

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS3\t"
        + check_training_stage_evidence.CHECKPOINT_SMOKE_VIOLATION
    }

    evidence_data["scopes"][0]["stages"]["S5"]["result"] = (
        "Three primary metrics passed."
    )
    evidence_path.write_text(
        yaml.safe_dump(evidence_data, sort_keys=False), encoding="utf-8"
    )
    path.write_text(
        text.replace(
            "achieved with training-seed n=3",
            "achieved with matched training-seed n=3",
        ),
        encoding="utf-8",
    )

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS3\t"
        + check_training_stage_evidence.CHECKPOINT_SMOKE_VIOLATION
    }


def test_refresh_checkpoint_baseline_changes_exactly_one_existing_entry(
    tmp_path: Path,
) -> None:
    first = write_typed_training_md(
        tmp_path, "layout-dm", complete_training_evidence("layout-dm")
    )
    second = write_typed_training_md(
        tmp_path, "layout-flow", complete_training_evidence("layout-flow")
    )
    baseline = (
        tmp_path / check_training_stage_evidence.CHECKPOINT_GATE_BASELINE_RELATIVE_PATH
    )
    baseline.parent.mkdir(parents=True, exist_ok=True)
    unchanged_entry = "models/layout-flow/TRAINING.md\tlegacy-flow-hash"
    baseline.write_text(
        "# Preserve this header.\n"
        "models/layout-dm/TRAINING.md\tlegacy-dm-hash\n"
        f"{unchanged_entry}\n",
        encoding="utf-8",
    )

    check_training_stage_evidence.refresh_checkpoint_baseline_entry(
        tmp_path, "models/layout-dm/TRAINING.md"
    )

    entries = baseline.read_text(encoding="utf-8").splitlines()
    assert entries[0] == "# Preserve this header."
    assert entries[2] == unchanged_entry
    assert entries[1] == (
        "models/layout-dm/TRAINING.md\t"
        + check_training_stage_evidence.s5_yaml_record_signature(
            first, first.read_text(encoding="utf-8"), tmp_path
        )
    )
    assert second.is_file()


def test_refresh_checkpoint_baseline_rejects_unknown_entry(tmp_path: Path) -> None:
    baseline = (
        tmp_path / check_training_stage_evidence.CHECKPOINT_GATE_BASELINE_RELATIVE_PATH
    )
    baseline.parent.mkdir(parents=True, exist_ok=True)
    baseline.write_text("models/layout-dm/TRAINING.md\tlegacy-hash\n", encoding="utf-8")

    with pytest.raises(ValueError, match="path must name an existing"):
        check_training_stage_evidence.refresh_checkpoint_baseline_entry(
            tmp_path, "models/not-known/TRAINING.md"
        )


def test_checkpoint_gate_grandfathering_keeps_the_same_eight_documents() -> None:
    baseline_path = (
        check_training_stage_evidence.ROOT
        / check_training_stage_evidence.CHECKPOINT_GATE_BASELINE_RELATIVE_PATH
    )
    entries = baselines.read_entry_baseline(baseline_path)
    paths = {entry.split("\t", maxsplit=1)[0] for entry in entries}

    assert paths == {
        "models/canvas-vae/TRAINING.md",
        "models/cgb-dm/TRAINING.md",
        "models/dlt/TRAINING.md",
        "models/layout-corrector/TRAINING.md",
        "models/layout-diffusion/TRAINING.md",
        "models/layout-dm/TRAINING.md",
        "models/layout-flow/TRAINING.md",
        "models/radm/TRAINING.md",
    }
    assert len(entries) == 8
    assert (
        check_training_stage_evidence.checkpoint_gate_entries(
            check_training_stage_evidence.ROOT
        )
        == set()
    )


def test_checkpoint_gate_baseline_rejects_missing_added_or_duplicate_paths(
    tmp_path: Path,
) -> None:
    canonical_baseline = (
        check_training_stage_evidence.ROOT
        / check_training_stage_evidence.CHECKPOINT_GATE_BASELINE_RELATIVE_PATH
    )
    baseline = tmp_path / "checkpoint-baseline.txt"
    original_text = canonical_baseline.read_text(encoding="utf-8")
    original_lines = original_text.splitlines()
    entry_lines = [line for line in original_lines if line and not line.startswith("#")]
    assert len(entry_lines) == 8
    baseline.write_text(original_text, encoding="utf-8")
    check_training_stage_evidence.validate_checkpoint_gate_baseline_paths(baseline)
    assert baseline.read_text(encoding="utf-8") == original_text

    header_lines = [line for line in original_lines if not line or line.startswith("#")]
    malformed_entries = (
        entry_lines[1:],
        [*entry_lines, "models/extra/TRAINING.md\textra-hash"],
        [*entry_lines, entry_lines[0]],
    )
    for entries in malformed_entries:
        baseline.write_text(
            "\n".join([*header_lines, *entries]) + "\n", encoding="utf-8"
        )
        with pytest.raises(ValueError, match="exactly the approved paths"):
            check_training_stage_evidence.validate_checkpoint_gate_baseline_paths(
                baseline
            )


def test_grandfathered_s5_record_keeps_its_existing_missing_checkpoint_evidence(
    tmp_path: Path,
) -> None:
    path = write_typed_training_md(
        tmp_path,
        "layout-dm",
        complete_training_evidence_without_checkpoint_smoke("layout-dm"),
    )
    write_checkpoint_grandfather_baseline(
        tmp_path, path, path.read_text(encoding="utf-8")
    )
    manifest = tmp_path / ".cache" / "pkg" / "full-run" / "manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text('{"source_commit":"existing"}\n', encoding="utf-8")

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == set()


def test_new_s5_record_without_checkpoint_smoke_fails(tmp_path: Path) -> None:
    path = write_typed_training_md(
        tmp_path,
        "layout-dm",
        complete_training_evidence_without_checkpoint_smoke("layout-dm"),
    )
    write_checkpoint_grandfather_baseline(
        tmp_path, path, path.read_text(encoding="utf-8")
    )
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "training-seed n=3", "training-seed n=4"
        ),
        encoding="utf-8",
    )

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
    write_typed_training_md(
        tmp_path,
        "layout-dm",
        complete_training_evidence_without_checkpoint_smoke("layout-dm"),
    )

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS3\t"
        + check_training_stage_evidence.CHECKPOINT_SMOKE_VIOLATION
    }


def test_pending_scope_with_pending_s5_fields_passes(tmp_path: Path) -> None:
    evidence = complete_training_evidence("layout-dm")
    pending = pending_s5_scope(evidence.scopes[0])
    evidence = evidence.model_copy(update={"scopes": [pending]})
    training_md = write_typed_training_md(tmp_path, "layout-dm", evidence)
    training_md.write_text(
        training_md.read_text(encoding="utf-8").replace(
            "Package training reproduction is achieved with training-seed n=3.",
            "S5 full-run comparison is pending and is not claimed.",
        ),
        encoding="utf-8",
    )

    assert check_training_stage_evidence.current_entries(tmp_path) == set()
    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == set()
    pending_row = next(
        line
        for line in training_md.read_text(encoding="utf-8").splitlines()
        if "| S5" in line
    )
    assert pending_row.split("|")[2].strip() == "pending"
    assert pending_row.split("|")[3].strip().strip("`") == "pending"


def test_pending_s5_scope_rejects_completed_prose_claim(tmp_path: Path) -> None:
    evidence = complete_training_evidence("layout-dm")
    pending = pending_s5_scope(evidence.scopes[0])
    evidence = evidence.model_copy(update={"scopes": [pending]})
    write_typed_training_md(tmp_path, "layout-dm", evidence)

    assert check_training_stage_evidence.current_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS5\tcompleted S5 claim conflicts with pending evidence"
    }


def test_each_pending_claim_baseline_entry_is_required(tmp_path: Path) -> None:
    expected = {
        "models/layout-dm/TRAINING.md\tS5\tcompleted S5 claim conflicts with pending evidence",
        "models/layout-flow/TRAINING.md\tS5\tcompleted S5 claim conflicts with pending evidence",
    }
    for package in ("layout-dm", "layout-flow"):
        evidence = complete_training_evidence(package)
        pending = pending_s5_scope(evidence.scopes[0])
        evidence = evidence.model_copy(update={"scopes": [pending]})
        write_typed_training_md(tmp_path, package, evidence)

    baseline = tmp_path / "baseline.txt"
    baselines.write_entry_baseline(baseline, expected)
    assert (
        check_training_stage_evidence.check_training_stage_evidence(tmp_path, baseline)
        == 0
    )

    for missing_entry in expected:
        baselines.write_entry_baseline(baseline, expected - {missing_entry})
        assert (
            check_training_stage_evidence.check_training_stage_evidence(
                tmp_path, baseline
            )
            == 1
        )


def test_complete_scope_without_checkpoint_smoke_fails_with_pending_sibling(
    tmp_path: Path,
) -> None:
    evidence = complete_training_evidence_without_checkpoint_smoke("layout-dm")
    pending = pending_s5_scope(evidence.scopes[0])
    evidence = evidence.model_copy(update={"scopes": [evidence.scopes[0], pending]})
    write_typed_training_md(tmp_path, "layout-dm", evidence)

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS3\t"
        + check_training_stage_evidence.CHECKPOINT_SMOKE_VIOLATION
    }


def test_crello_s5_loop_passes_and_still_checks_s3_smoke(tmp_path: Path) -> None:
    evidence = complete_training_evidence("canvas-vae")
    scope = evidence.scopes[0]
    stages = dict(scope.stages)
    stages["S5"] = stages["S5"].model_copy(
        update={
            "command": (
                'for SEED in 0 1 2; do CUDA_VISIBLE_DEVICES="${GPU}" '
                'NVIDIA_TF32_OVERRIDE=0 UV_PROJECT_ENVIRONMENT="${ENV_DIR}" '
                'uv run --frozen --no-sync --project "${SOURCE_TREE}" '
                "--package canvas-vae --extra training traingen fit --config "
                "models/canvas-vae/configs/training/canvas_vae_crello.yaml "
                '--seed_everything="${SEED}" --trainer.accelerator=gpu '
                "--trainer.devices=1 --trainer.precision=32-true "
                "--trainer.max_epochs=500 --trainer.log_every_n_steps=50 "
                "--trainer.enable_progress_bar=false --data.init_args.num_workers=8 "
                '--trainer.default_root_dir="${OUTPUT_DIR}/seed-${SEED}" '
                '--model.init_args.data_dir="${DATA_DIR}" '
                '--model.init_args.fixture_dir="${CACHE_DIR}" '
                '--data.init_args.data_dir="${DATA_DIR}" '
                '--data.init_args.fixture_dir="${CACHE_DIR}"; done'
            )
        }
    )
    evidence = evidence.model_copy(
        update={"scopes": [scope.model_copy(update={"stages": stages})]}
    )
    write_typed_training_md(tmp_path, "canvas-vae", evidence)

    assert check_training_stage_evidence.current_entries(tmp_path) == set()
    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == set()

    stages["S3"] = stages["S3"].model_copy(update={"checkpoint_smoke": None})
    evidence = evidence.model_copy(
        update={
            "scopes": [scope.model_copy(update={"stages": stages})],
        }
    )
    write_typed_training_md(tmp_path, "canvas-vae", evidence)
    assert check_training_stage_evidence.current_entries(tmp_path) == set()
    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == {
        "models/canvas-vae/TRAINING.md\tS3\t"
        + check_training_stage_evidence.CHECKPOINT_SMOKE_VIOLATION
    }


@pytest.mark.parametrize(
    "command",
    [
        "for SEED in 0 1 2; do uv run pytest; done",
        "for SEED in 0 1; do uv run --package pkg pytest; done",
        "for SEED in 0 1 2; do uv run --package pkg pytest && touch marker; done",
        "for SEED in 0 1 2; do uv run --package pkg pytest; done; touch marker",
    ],
)
def test_rerunnable_command_rejects_other_shell_control_flow(command: str) -> None:
    assert not check_training_stage_evidence.is_rerunnable_command(command)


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


def test_pre_rule_full_run_checkpoint_passes_with_unreachable_source_commit(
    tmp_path: Path,
) -> None:
    write_typed_pre_rule_full_run_checkpoint_evidence(
        tmp_path, "layout-dm", "2026-10-26T14:07:59+09:00"
    )
    manifest = tmp_path / ".cache" / "pkg" / "full-run" / "manifest.json"
    source_commit = json.loads(manifest.read_text(encoding="utf-8"))["source_commit"]
    manifest.unlink()
    unreachable_commit = "f" * 40
    evidence_path = tmp_path / "models" / "layout-dm" / "training-evidence.yaml"
    document = yaml.safe_load(evidence_path.read_text(encoding="utf-8"))
    original_result = document["scopes"][0]["stages"]["S5"]["result"]
    updated_result = original_result.replace(source_commit, unreachable_commit)
    assert source_commit in original_result
    assert updated_result != original_result
    document["scopes"][0]["stages"]["S5"]["result"] = updated_result
    evidence_path.write_text(
        yaml.safe_dump(document, sort_keys=False), encoding="utf-8"
    )
    evidence = check_training_stage_evidence.TrainingEvidence.model_validate(document)
    write_typed_training_md(tmp_path, "layout-dm", evidence)

    assert source_commit != unreachable_commit

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == set()


def test_pre_rule_full_run_checkpoint_requires_smoke_command_to_be_not_required(
    tmp_path: Path,
) -> None:
    write_typed_pre_rule_full_run_checkpoint_evidence(
        tmp_path, "layout-dm", "2026-10-26T14:07:59+09:00"
    )
    training_md = tmp_path / "models" / "layout-dm" / "TRAINING.md"
    replace_generated_stage_cell(
        training_md,
        "S3",
        4,
        "`not recorded`",
    )

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS3\t"
        + check_training_stage_evidence.CHECKPOINT_SMOKE_VIOLATION
    }


def test_pre_rule_s5_claim_accepts_the_default_model_checkpoint(tmp_path: Path) -> None:
    write_typed_pre_rule_full_run_checkpoint_evidence(
        tmp_path,
        "layout-dm",
        "2026-10-26T14:07:59+09:00",
        ".cache/pkg/full-run/checkpoints/epoch=0-step=12.ckpt",
    )
    config_path = (
        tmp_path / "models" / "layout-dm" / "configs" / "training" / "full.yaml"
    )
    config_path.write_text("trainer:\n  max_epochs: 10\n", encoding="utf-8")

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == set()


def test_pre_rule_s5_claim_accepts_save_all_top_k(tmp_path: Path) -> None:
    write_typed_pre_rule_full_run_checkpoint_evidence(
        tmp_path,
        "layout-dm",
        "2026-10-26T14:07:59+09:00",
    )
    config_path = (
        tmp_path / "models" / "layout-dm" / "configs" / "training" / "full.yaml"
    )
    config_path.write_text(
        "trainer:\n"
        "  callbacks:\n"
        "    - class_path: lightning.pytorch.callbacks.ModelCheckpoint\n"
        "      init_args:\n"
        "        save_top_k: -1\n"
        "        filename: best\n",
        encoding="utf-8",
    )

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == set()


def test_pre_rule_s5_claim_without_smoke_or_full_run_checkpoint_fails(
    tmp_path: Path,
) -> None:
    write_typed_training_md(
        tmp_path,
        "layout-dm",
        complete_training_evidence_without_checkpoint_smoke("layout-dm"),
    )

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS3\t"
        + check_training_stage_evidence.CHECKPOINT_SMOKE_VIOLATION
    }


def test_post_rule_s5_claim_rejects_full_run_checkpoint_without_smoke(
    tmp_path: Path,
) -> None:
    write_typed_pre_rule_full_run_checkpoint_evidence(
        tmp_path, "layout-dm", "2026-10-26T14:08:00+09:00"
    )

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS3\t"
        + check_training_stage_evidence.CHECKPOINT_SMOKE_VIOLATION
    }


def test_post_rule_s5_claim_rejects_cutoff_in_utc_without_smoke(
    tmp_path: Path,
) -> None:
    write_typed_pre_rule_full_run_checkpoint_evidence(
        tmp_path, "layout-dm", "2026-10-26T05:08:00Z"
    )

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS3\t"
        + check_training_stage_evidence.CHECKPOINT_SMOKE_VIOLATION
    }


def test_pre_rule_full_run_checkpoint_rejects_last_checkpoint(tmp_path: Path) -> None:
    write_typed_pre_rule_full_run_checkpoint_evidence(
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
    write_typed_pre_rule_full_run_checkpoint_evidence(
        tmp_path, "layout-dm", "2026-10-26T14:07:59+09:00"
    )
    manifest = tmp_path / ".cache" / "pkg" / "full-run" / "manifest.json"
    manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
    manifest_data["launched_at"] = "2026-10-26T14:07:58+09:00"
    manifest.write_text(
        json.dumps(manifest_data),
        encoding="utf-8",
    )

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS3\t"
        + check_training_stage_evidence.CHECKPOINT_SMOKE_VIOLATION
    }


def test_pre_rule_full_run_checkpoint_rejects_manifest_mismatch(tmp_path: Path) -> None:
    write_typed_pre_rule_full_run_checkpoint_evidence(
        tmp_path, "layout-dm", "2026-10-26T14:07:59+09:00"
    )
    manifest = tmp_path / ".cache" / "pkg" / "full-run" / "manifest.json"
    manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
    manifest_data["source_commit"] = "f" * 40
    manifest.write_text(
        json.dumps(manifest_data),
        encoding="utf-8",
    )

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == {
        "models/layout-dm/TRAINING.md\tS3\t"
        + check_training_stage_evidence.CHECKPOINT_SMOKE_VIOLATION
    }


@pytest.mark.parametrize(
    "extra_arguments",
    [
        ["-c", "models/layout-dm/configs/training/smoke.yaml"],
        ["--trainer", '{"enable_checkpointing": false}'],
        ['--trainer={"callbacks":[]}'],
        ["--ckpt_path", ".cache/pkg/resume.ckpt"],
        ["--model.batch_size=1"],
        ["--data.batch_size=1"],
        ["--print_config"],
        ["--trainer.max_epochs", "1"],
    ],
)
def test_checkpoint_smoke_rejects_arguments_outside_the_allowlist(
    extra_arguments: list[str],
) -> None:
    s3 = complete_training_evidence("layout-dm").scopes[0].stages["S3"]
    assert s3.checkpoint_smoke is not None

    assert not check_training_stage_evidence.checkpoint_smoke_argv_is_valid(
        [*s3.checkpoint_smoke.argv, *extra_arguments]
    )


def test_checkpoint_smoke_allows_validation_every_epoch_override() -> None:
    scope = complete_training_evidence("layout-dm").scopes[0]
    smoke = scope.stages["S3"].checkpoint_smoke
    assert smoke is not None

    assert check_training_stage_evidence.checkpoint_smoke_argv_is_valid(
        [*smoke.argv, "--trainer.check_val_every_n_epoch=1"],
        scope.full_run_config,
    )


@pytest.mark.parametrize(
    "prefix",
    [
        ["echo"],
        ["uv", "run", "--package", "layout-dm", "--extra", "training", "echo"],
    ],
)
def test_checkpoint_smoke_requires_a_production_entry_point(
    prefix: list[str],
) -> None:
    smoke = (
        complete_training_evidence("layout-dm").scopes[0].stages["S3"].checkpoint_smoke
    )
    assert smoke is not None
    arguments = smoke.argv[smoke.argv.index("--config") :]

    assert not check_training_stage_evidence.checkpoint_smoke_argv_is_valid(
        [*prefix, "traingen", "fit", *arguments]
    )


def test_checkpoint_smoke_rejects_multiple_config_arguments() -> None:
    smoke = (
        complete_training_evidence("layout-dm").scopes[0].stages["S3"].checkpoint_smoke
    )
    assert smoke is not None

    assert not check_training_stage_evidence.checkpoint_smoke_argv_is_valid(
        [
            *smoke.argv,
            "--config",
            "models/layout-dm/configs/training/other.yaml",
        ]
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
    evidence = complete_training_evidence("layout-dm")
    scope = evidence.scopes[0]
    stages = dict(scope.stages)
    stages["S3"] = stages["S3"].model_copy(update={"checkpoint_path": checkpoint_path})
    evidence = evidence.model_copy(
        update={"scopes": [scope.model_copy(update={"stages": stages})]}
    )
    training_md = write_typed_training_md(tmp_path, "layout-dm", evidence)
    sections = check_training_stage_evidence.parse_stage_evidence_sections(
        training_md.read_text(encoding="utf-8")
    )

    assert not check_training_stage_evidence.is_bounded_production_checkpoint_smoke(
        sections[0][1]["S3"], sections[0][1]["S5"], "layout-dm", tmp_path
    )


def test_checkpoint_smoke_rejects_path_outside_callback_filename_pattern(
    tmp_path: Path,
) -> None:
    evidence = complete_training_evidence("layout-dm")
    scope = evidence.scopes[0]
    stages = dict(scope.stages)
    s3 = stages["S3"]
    assert s3.checkpoint_path is not None
    stages["S3"] = s3.model_copy(
        update={
            "checkpoint_path": Path(s3.checkpoint_path)
            .with_name("other.ckpt")
            .as_posix()
        }
    )
    evidence = evidence.model_copy(
        update={"scopes": [scope.model_copy(update={"stages": stages})]}
    )
    training_md = write_typed_training_md(tmp_path, "layout-dm", evidence)
    sections = check_training_stage_evidence.parse_stage_evidence_sections(
        training_md.read_text(encoding="utf-8")
    )

    assert not check_training_stage_evidence.is_bounded_production_checkpoint_smoke(
        sections[0][1]["S3"], sections[0][1]["S5"], "layout-dm", tmp_path
    )


def test_checkpoint_smoke_accepts_an_unmonitored_top_k_callback(
    tmp_path: Path,
) -> None:
    training_md = write_typed_training_md(
        tmp_path, "layout-dm", complete_training_evidence("layout-dm")
    )
    config_path = (
        tmp_path / "models" / "layout-dm" / "configs" / "training" / "full.yaml"
    )
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace(
            "monitor: val_loss", "monitor: null"
        ),
        encoding="utf-8",
    )
    evidence = check_training_stage_evidence.parse_stage_evidence_sections(
        training_md.read_text(encoding="utf-8")
    )

    assert check_training_stage_evidence.is_bounded_production_checkpoint_smoke(
        evidence[0][1]["S3"], evidence[0][1]["S5"], "layout-dm", tmp_path
    )


def test_checkpoint_smoke_accepts_the_implicit_default_top_k_callback(
    tmp_path: Path,
) -> None:
    evidence = complete_training_evidence("layout-dm")
    scope = evidence.scopes[0]
    stages = dict(scope.stages)
    stages["S3"] = stages["S3"].model_copy(
        update={
            "checkpoint_path": ".cache/layout-dm/s3/checkpoints/epoch=0-step=2.ckpt"
        }
    )
    evidence = evidence.model_copy(
        update={"scopes": [scope.model_copy(update={"stages": stages})]}
    )
    training_md = write_typed_training_md(tmp_path, "layout-dm", evidence)
    config_path = (
        tmp_path / "models" / "layout-dm" / "configs" / "training" / "full.yaml"
    )
    config_path.write_text("trainer:\n  enable_checkpointing: true\n", encoding="utf-8")
    evidence_rows = check_training_stage_evidence.parse_stage_evidence_sections(
        training_md.read_text(encoding="utf-8")
    )

    assert check_training_stage_evidence.is_bounded_production_checkpoint_smoke(
        evidence_rows[0][1]["S3"], evidence_rows[0][1]["S5"], "layout-dm", tmp_path
    )


def test_checkpoint_smoke_rejects_disabled_checkpointing(tmp_path: Path) -> None:
    training_md = write_typed_training_md(
        tmp_path, "layout-dm", complete_training_evidence("layout-dm")
    )
    config_path = (
        tmp_path / "models" / "layout-dm" / "configs" / "training" / "full.yaml"
    )
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace(
            "trainer:\n", "trainer:\n  enable_checkpointing: false\n"
        ),
        encoding="utf-8",
    )
    evidence = check_training_stage_evidence.parse_stage_evidence_sections(
        training_md.read_text(encoding="utf-8")
    )

    assert not check_training_stage_evidence.is_bounded_production_checkpoint_smoke(
        evidence[0][1]["S3"], evidence[0][1]["S5"], "layout-dm", tmp_path
    )


def test_checkpoint_smoke_config_must_match_launch_manifest(tmp_path: Path) -> None:
    evidence = complete_training_evidence("layout-dm")
    write_typed_training_md(tmp_path, "layout-dm", evidence)
    manifest = tmp_path / evidence.scopes[0].stages["S5"].manifest
    assert manifest is not None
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
    evidence = complete_training_evidence("layout-dm")
    write_typed_training_md(tmp_path, "layout-dm", evidence)
    manifest = tmp_path / evidence.scopes[0].stages["S5"].manifest
    assert manifest is not None
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        '{"config":"models/layout-dm/configs/training/full.yaml"}\n',
        encoding="utf-8",
    )

    assert check_training_stage_evidence.checkpoint_gate_entries(tmp_path) == set()


def test_new_s5_record_accepts_shipped_source_in_manifest_config(
    tmp_path: Path,
) -> None:
    evidence = complete_training_evidence("layout-dm")
    write_typed_training_md(tmp_path, "layout-dm", evidence)
    manifest = tmp_path / evidence.scopes[0].stages["S5"].manifest
    assert manifest is not None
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
    evidence_path = root / "models" / "layoutganpp" / "training-evidence.yaml"
    evidence = check_training_stage_evidence.load_training_evidence(evidence_path, root)
    layoutganpp_training = (evidence_path.parent / "TRAINING.md").read_text(
        encoding="utf-8"
    )
    assert check_training_stage_evidence.has_s5_claim(layoutganpp_training)
    complete_scopes = [
        scope for scope in evidence.scopes if scope.stages["S5"].status == "complete"
    ]
    assert complete_scopes
    assert all(
        scope.stages["S3"].checkpoint_smoke is not None for scope in complete_scopes
    )
    assert check_training_stage_evidence.checkpoint_gate_entries(root) == set()
