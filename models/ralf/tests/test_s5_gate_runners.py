from __future__ import annotations

import importlib.util
import csv
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import cast
from uuid import uuid4

import pytest


ROOT = Path(__file__).parents[3]
RUNNERS = ROOT / "models" / "ralf" / "tests" / "vendor_parity"


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise AssertionError(f"could not load runner: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _table_rows() -> dict[str, dict[str, object]]:
    text = (ROOT / "models" / "ralf" / "TRAINING.md").read_text(encoding="utf-8")
    table = text.split("### CGL label S5 comparison", 1)[1].split(
        "The ten score artifacts", 1
    )[0]
    rows: dict[str, dict[str, object]] = {}
    for line in table.splitlines():
        if not line.startswith("| `"):
            continue
        columns = [column.strip() for column in line.split("|")[1:-1]]
        metric = columns[0].strip("`")

        def parse_summary(value: str) -> tuple[float, float, float]:
            mean, separator, bounds = value.partition(" [")
            if not separator or not bounds.endswith("]"):
                raise AssertionError(f"invalid summary cell: {value}")
            minimum, separator, maximum = bounds[:-1].partition(", ")
            if not separator:
                raise AssertionError(f"invalid summary bounds: {value}")
            return float(mean), float(minimum), float(maximum)

        package_summary = parse_summary(columns[3])
        vendor_summary = parse_summary(columns[4])
        rows[metric] = {
            "package": tuple(float(value) for value in columns[1].split(" / ")),
            "vendor": tuple(float(value) for value in columns[2].split(" / ")),
            "package_summary": package_summary,
            "vendor_summary": vendor_summary,
            "package_mean_in_vendor_range": columns[5] == "yes",
            "vendor_mean_in_package_range": columns[6] == "yes",
            "welch_p": float(columns[7]),
        }
    return rows


def test_statistics_reproduce_every_cgl_label_table_row() -> None:
    runner = _load("ralf_s5_statistics", RUNNERS / "summarize_s5_statistics.py")
    reference = _table_rows()
    assert set(reference) == set(runner.METRICS)
    package = {metric: reference[metric]["package"] for metric in runner.METRICS}
    vendor = {metric: reference[metric]["vendor"] for metric in runner.METRICS}

    rows = runner.compare_scores(package, vendor)

    for metric in runner.METRICS:
        expected = reference[metric]
        row = cast(Mapping[str, object], rows[metric])
        package_summary = cast(tuple[float, float, float], expected["package_summary"])
        vendor_summary = cast(tuple[float, float, float], expected["vendor_summary"])
        assert row["package_seed_values"] == expected["package"]
        assert row["vendor_seed_values"] == expected["vendor"]
        assert row["package_mean"] == pytest.approx(package_summary[0])
        assert row["package_range"] == pytest.approx(package_summary[1:])
        assert row["vendor_mean"] == pytest.approx(vendor_summary[0])
        assert row["vendor_range"] == pytest.approx(vendor_summary[1:])
        assert (
            row["package_mean_in_vendor_range"]
            is expected["package_mean_in_vendor_range"]
        )
        assert (
            row["vendor_mean_in_package_range"]
            is expected["vendor_mean_in_package_range"]
        )
        assert row["welch_p"] == pytest.approx(expected["welch_p"], abs=1e-6)


def test_statistics_cpu_smoke_recreates_report_files(tmp_path: Path) -> None:
    output = tmp_path / "statistics.json"
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}

    subprocess.run(
        [
            sys.executable,
            "-I",
            str(RUNNERS / "summarize_s5_statistics.py"),
            "--cpu-smoke",
            "--output",
            str(output),
        ],
        check=True,
        env=environment,
        capture_output=True,
        text=True,
    )

    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["gate_eligible"] is False
    assert len(result["metrics"]) == 15
    assert "standard-library" in result["welch_implementation"]
    assert "no pass threshold" in result["welch_interpretation"]
    assert output.with_suffix(".md").is_file()


def test_evaluation_cpu_smoke_runs_original_command_shape(tmp_path: Path) -> None:
    output_dir = tmp_path / "evaluation"
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}

    subprocess.run(
        [
            sys.executable,
            "-I",
            str(RUNNERS / "run_s5_evaluation.py"),
            "--system",
            "package",
            "--seed",
            "1",
            "--output-dir",
            str(output_dir),
            "--cpu-smoke",
        ],
        check=True,
        env=environment,
        capture_output=True,
        text=True,
    )

    result = json.loads((output_dir / "evaluation.json").read_text(encoding="utf-8"))
    assert result["status"] == "CPU_SMOKE"
    assert result["gate_eligible"] is False
    assert result["evaluator_command"].split()[1] == "-u"
    assert result["dataset_path"] == "<cpu-smoke>/dataset"
    assert "--run-on-local --batch-size 32" in result["evaluator_command"]


def test_manifest_cpu_smoke_records_artifacts_and_timezone() -> None:
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}

    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            str(RUNNERS / "run_s5_manifest.py"),
            "--cpu-smoke",
        ],
        check=True,
        env=environment,
        capture_output=True,
        text=True,
    )

    assert "CPU_SMOKE PASS manifest fields" in completed.stdout


def test_seed_queue_cpu_smoke_refuses_stale_source_without_effects() -> None:
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}

    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            str(RUNNERS / "run_s5_seed_queue.py"),
            "--cpu-smoke",
        ],
        check=True,
        env=environment,
        capture_output=True,
        text=True,
    )

    assert "mismatch has no effects" in completed.stdout
    assert "matched queue completes" in completed.stdout


def test_seed_queue_reports_output_under_external_output_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    runner = _load("ralf_seed_queue_external_output", RUNNERS / "run_s5_seed_queue.py")
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    output_root = tmp_path / "external-outputs"
    marker = output_root / "package" / "seed-1" / "done"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    command = [
        sys.executable,
        "-c",
        "from pathlib import Path; import sys; Path(sys.argv[1]).write_text('ok')",
        str(marker),
    ]

    runner._run_queue(
        {"source_commit": "live", "config": "config.yaml"},
        [
            {
                "system": "package",
                "seed": 1,
                "config": "config.yaml",
                "output_dir": "package/seed-1",
                "command": command,
            }
        ],
        output_root,
        checkout,
        head=lambda _: "live",
    )

    assert marker.read_text(encoding="utf-8") == "ok"
    assert "completed package seed 1: package/seed-1" in capsys.readouterr().out


def test_loss_envelope_cpu_smoke_runs_tiny_matched_commands() -> None:
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            str(RUNNERS / "run_cgl_label_loss_envelope.py"),
            "--cpu-smoke",
        ],
        check=True,
        env=environment,
        capture_output=True,
        text=True,
    )
    result = json.loads(completed.stdout)

    assert result["run_kind"] == "cpu_smoke"
    assert result["gate_eligible"] is False
    assert "passed" not in result
    assert len(result["seed_results"]) == 3
    first_seed = result["seed_results"]["1"]
    assert first_seed["source_commits"] == {
        "original": "smoke",
        "package": "smoke",
    }
    assert first_seed["config_sha256"] == {"original": "smoke", "package": "smoke"}
    assert "13% (87% pass)" in result["false_reject_note"]


def test_loss_envelope_preflights_every_output_before_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = _load("ralf_loss_envelope", RUNNERS / "run_cgl_label_loss_envelope.py")
    launched: list[list[str]] = []
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda command, **kwargs: launched.append(command),
    )
    runs = [
        {
            "system": system,
            "seed": 1,
            "command": ["must-not-run"],
            "cwd": str(tmp_path),
            "output_dir": output,
        }
        for system, output in (("original", "first"), ("package", "../escape"))
    ]

    with pytest.raises(ValueError):
        runner._run_commands(runs, tmp_path / "runs", runner.MINIMUM_UPDATES)

    assert launched == []
    assert not (tmp_path / "runs").exists()


def test_lockstep_cpu_smoke_runs_both_phases() -> None:
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    output = (
        ROOT
        / ".cache"
        / "ralf"
        / "training-reproduction"
        / "cgl"
        / "label"
        / "lockstep"
        / f"test-smoke-{uuid4().hex}"
    )
    try:
        subprocess.run(
            [
                sys.executable,
                str(RUNNERS / "run_cgl_label_300_lockstep.py"),
                "--output",
                str(output),
                "--cpu-smoke",
            ],
            check=True,
            env=environment,
            capture_output=True,
            text=True,
        )
        result = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        assert result["gate_eligible"] is False
        assert result["passed"] is True
        assert set(result["first_exceedance"]) == {"cross_system", "noise_floor"}
        assert (output / "cross_system.jsonl").is_file()
        assert (output / "noise_floor.jsonl").is_file()
    finally:
        shutil.rmtree(output, ignore_errors=True)


def test_gpu_bound_cpu_smoke_reaps_child_and_writes_samples(tmp_path: Path) -> None:
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    output = tmp_path / "gpu-bound"
    subprocess.run(
        [
            sys.executable,
            "-I",
            str(RUNNERS / "run_cgl_label_gpu_bound.py"),
            "--cpu-smoke",
            "--duration-seconds",
            "1",
            "--output-dir",
            str(output),
        ],
        check=True,
        env=environment,
        capture_output=True,
        text=True,
    )
    result = json.loads((output / "result.json").read_text(encoding="utf-8"))
    assert result["gate_eligible"] is False
    assert result["sample_count"] > 0
    assert result["child_reaped"] is True
    assert result["process_group_reaped"] is True
    with (output / "telemetry.csv").open(encoding="utf-8", newline="") as stream:
        telemetry = list(csv.DictReader(stream))
    assert telemetry
    assert str(result["child_pid"]) in {row["process_pid"] for row in telemetry}


def test_gpu_sampler_binds_training_to_the_sampled_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _load("ralf_gpu_bound_environment", RUNNERS / "run_cgl_label_gpu_bound.py")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "91")

    production_environment = runner._child_environment(4, cpu_smoke=False)
    smoke_environment = runner._child_environment(None, cpu_smoke=True)

    assert production_environment["CUDA_VISIBLE_DEVICES"] == "4"
    assert smoke_environment["CUDA_VISIBLE_DEVICES"] == ""


def test_stage_device_policy_limits_cpu_to_s4_and_marks_it_non_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.syspath_prepend(str(RUNNERS))
    stages = _load("ralf_training_stages", RUNNERS / "run_training_stages.py")
    assert stages._device("cpu", stages.RalfTrainingStage.s4).type == "cpu"
    assert not stages._gate_eligible(stages._device("cpu", stages.RalfTrainingStage.s4))
    assert stages._gate_eligible(stages.torch.device("cuda"))
    with pytest.raises(RuntimeError, match="only for the loader-stream check"):
        stages._device("cpu", stages.RalfTrainingStage.s3)
    monkeypatch.setattr(sys, "argv", ["run_training_stages.py", "--help"])
    with pytest.raises(SystemExit) as help_exit:
        stages._parse_args()
    assert help_exit.value.code == 0
    help_text = capsys.readouterr().out
    assert "device recorded in TRAINING.md" in help_text
    assert "Default: cuda." in help_text
    monkeypatch.setenv("RALF_DATA_ROOT", str(tmp_path))
    assert stages._data_root(Path.cwd()) == tmp_path
    monkeypatch.setenv("RALF_DATA_ROOT", "relative")
    with pytest.raises(ValueError, match="RALF_DATA_ROOT must be absolute"):
        stages._data_root(Path.cwd())


def test_gpu_runner_uses_absolute_ralf_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = _load("ralf_gpu_bound", RUNNERS / "run_cgl_label_gpu_bound.py")
    monkeypatch.setenv("RALF_DATA_ROOT", str(tmp_path))
    args = SimpleNamespace(cache_dir=Path.cwd(), data_root=None)
    assert runner._data_root(args) == tmp_path
    monkeypatch.setenv("RALF_DATA_ROOT", "relative")
    with pytest.raises(ValueError, match="must be absolute"):
        runner._data_root(args)
