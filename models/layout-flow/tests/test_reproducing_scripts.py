from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import TypedDict

import pytest


ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = ROOT / "models" / "layout-flow" / "reproduce"


class RecordedCommand(TypedDict):
    name: str
    args: list[str]
    cwd: str
    cuda: str | None
    parity: str | None


@pytest.fixture
def record_commands(tmp_path: Path) -> tuple[Path, Path]:
    """Install local uv and git stand-ins that record wrapper calls."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log_path = tmp_path / "commands.jsonl"
    recorder = """#!/usr/bin/env python3
import json
import os
import pathlib
import sys
path = pathlib.Path(os.environ['REPRO_LOG'])
calls = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
entry = {
    'name': pathlib.Path(sys.argv[0]).name,
    'args': sys.argv[1:],
    'cwd': os.getcwd(),
    'cuda': os.getenv('CUDA_VISIBLE_DEVICES'),
    'parity': os.getenv('PARITY_REQUIRE'),
}
with path.open('a') as stream:
    stream.write(json.dumps(entry) + '\\n')
if (
    entry['name'] == 'uv'
    and os.getenv('FAIL_FIRST_UV')
    and not any(call['name'] == 'uv' for call in calls)
):
    raise SystemExit(17)
"""
    for name in ("uv", "git"):
        executable = bin_dir / name
        executable.write_text(recorder, encoding="utf-8")
        executable.chmod(0o755)

    return bin_dir, log_path


def _run(
    tmp_path: Path,
    record_commands: tuple[Path, Path],
    script: str,
    *args: str,
    fail_first_uv: bool = False,
    cuda_device: str | None = None,
) -> subprocess.CompletedProcess[str]:
    bin_dir, log_path = record_commands
    env = os.environ | {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "REPRO_LOG": str(log_path),
    }
    if fail_first_uv:
        env["FAIL_FIRST_UV"] = "1"
    if cuda_device is not None:
        env["CUDA_VISIBLE_DEVICES"] = cuda_device

    return subprocess.run(
        ["bash", str(SCRIPT_DIR / script), *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _calls(record_commands: tuple[Path, Path]) -> list[RecordedCommand]:
    _, log_path = record_commands
    return [json.loads(line) for line in log_path.read_text().splitlines()]


def test_help_exits_before_git_or_uv_for_every_reproduction_script(
    tmp_path: Path, record_commands: tuple[Path, Path]
) -> None:
    for script in (
        "get-assets.sh",
        "generate-references.sh",
        "convert-checkpoints.sh",
        "smoke-test-loading.sh",
        "run-parity-checks.sh",
    ):
        result = _run(tmp_path, record_commands, script, "--help")

        assert result.returncode == 0
        assert result.stdout.startswith("usage:")
        assert not Path(record_commands[1]).exists()


def test_get_assets_runs_source_setup_and_checkpoint_download_in_root(
    tmp_path: Path, record_commands: tuple[Path, Path]
) -> None:
    result = _run(tmp_path, record_commands, "get-assets.sh")

    assert result.returncode == 0
    calls = _calls(record_commands)
    assert [call["name"] for call in calls] == ["git", "uv"]
    assert calls[0]["args"] == ["submodule", "update", "--init", "vendor/layout-flow"]
    assert calls[1]["args"] == [
        "run",
        "--locked",
        "--package",
        "layout-flow",
        "models/layout-flow/scripts/download_original.py",
    ]
    assert all(call["cwd"] == str(ROOT) for call in calls)


def test_reference_script_sets_gpu_for_all_reference_datasets(
    tmp_path: Path, record_commands: tuple[Path, Path]
) -> None:
    result = _run(
        tmp_path, record_commands, "generate-references.sh", cuda_device="GPU-0"
    )

    assert result.returncode == 0
    call = _calls(record_commands)[0]
    assert call["cuda"] == "GPU-0"
    assert call["args"] == [
        "run",
        "--locked",
        "--package",
        "layout-flow",
        "--extra",
        "vendor",
        "models/layout-flow/scripts/generate_reference_outputs.py",
        "--dataset",
        "all",
    ]


def test_conversion_keeps_both_releases_and_optional_trained_checkpoint(
    tmp_path: Path, record_commands: tuple[Path, Path]
) -> None:
    checkpoint = ".cache/layout-flow/training-runs/rico25/checkpoints/model.ckpt"
    result = _run(tmp_path, record_commands, "convert-checkpoints.sh", checkpoint)

    assert result.returncode == 0
    calls = _calls(record_commands)
    assert [call["args"][-2:] for call in calls] == [
        ["--dataset", "publaynet"],
        ["--dataset", "rico25"],
        ["--output-dir", ".cache/layout-flow/converted-trained/rico25"],
    ]
    assert all("--extra" in call["args"] for call in calls[:2])
    assert "--extra" not in calls[2]["args"]
    assert calls[2]["args"][calls[2]["args"].index("--checkpoint") + 1] == checkpoint


def test_parity_script_stops_when_first_suite_fails(
    tmp_path: Path, record_commands: tuple[Path, Path]
) -> None:
    result = _run(
        tmp_path,
        record_commands,
        "run-parity-checks.sh",
        fail_first_uv=True,
        cuda_device="0",
    )

    assert result.returncode == 17
    calls = _calls(record_commands)
    assert len(calls) == 1
    assert calls[0]["cuda"] == "0"
    assert "models/layout-flow/tests/vendor_parity" in calls[0]["args"]


def test_gpu_scripts_require_one_device_before_running_uv(
    tmp_path: Path, record_commands: tuple[Path, Path]
) -> None:
    for script in ("generate-references.sh", "run-parity-checks.sh"):
        result = _run(tmp_path, record_commands, script)

        assert result.returncode == 2
        assert "Set CUDA_VISIBLE_DEVICES" in result.stderr
        assert not Path(record_commands[1]).exists()
