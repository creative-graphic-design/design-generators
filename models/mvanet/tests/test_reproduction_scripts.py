from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest


SCRIPT_NAMES = (
    "get-assets.sh",
    "convert-checkpoints.sh",
    "smoke-test-loading.sh",
    "run-parity-checks.sh",
)
GUIDE_PATH = Path(__file__).parents[1] / "REPRODUCING.md"
PARITY_ENVIRONMENT = (
    "PARITY_REQUIRE",
    "MVANET_PARITY_CHECKPOINT",
    "MVANET_PARITY_VENDOR_ROOT",
    "MVANET_PARITY_MODEL_PATH",
    "MVANET_PARITY_NATURAL_IMAGE",
    "MVANET_PARITY_RESULT",
)
UNSET_PARITY = ["<unset>"] * len(PARITY_ENVIRONMENT)
CALL_FIELDS = 9


def test_guide_uses_reproduction_wrappers_in_workflow_order() -> None:
    text = GUIDE_PATH.read_text(encoding="utf-8")
    headings = (
        "Get Assets",
        "Check Data",
        "Generate References",
        "Convert Checkpoints",
        "Smoke-Test Loading",
        "Run Parity Checks",
    )
    positions = [text.index(f"## {heading}") for heading in headings]
    commands = [
        block.partition("\n```")[0].strip() for block in text.split("```bash\n")[1:]
    ]

    assert positions == sorted(positions)
    assert commands == [
        "bash models/mvanet/reproduce/get-assets.sh",
        "bash models/mvanet/reproduce/convert-checkpoints.sh",
        "bash models/mvanet/reproduce/smoke-test-loading.sh",
        "bash models/mvanet/reproduce/run-parity-checks.sh",
    ]


@pytest.fixture
def fake_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, Path]:
    repo_root = tmp_path / "repo"
    reproduce_dir = repo_root / "models" / "mvanet" / "reproduce"
    shutil.copytree(Path(__file__).parents[1] / "reproduce", reproduce_dir)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    call_log = tmp_path / "calls.log"
    recorder = """#!/usr/bin/env bash
printf '%s\\0' "${0##*/}" "$PWD" "${CUDA_VISIBLE_DEVICES-<unset>}" \\
  "${PARITY_REQUIRE-<unset>}" "${MVANET_PARITY_CHECKPOINT-<unset>}" \\
  "${MVANET_PARITY_VENDOR_ROOT-<unset>}" "${MVANET_PARITY_MODEL_PATH-<unset>}" \\
  "${MVANET_PARITY_NATURAL_IMAGE-<unset>}" "${MVANET_PARITY_RESULT-<unset>}" \\
  "$@" >> "$CALL_LOG"
printf '\\037' >> "$CALL_LOG"
"""
    for name in ("git", "uv", "curl", "mkdir"):
        executable = fake_bin / name
        executable.write_text(recorder, encoding="utf-8")
        executable.chmod(0o755)

    monkeypatch.setenv("CALL_LOG", str(call_log))
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ['PATH']}")
    return repo_root, reproduce_dir, call_log


def run_script(
    repo_root: Path,
    reproduce_dir: Path,
    name: str,
    *arguments: str,
) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ""
    for variable in PARITY_ENVIRONMENT:
        environment.pop(variable, None)

    return subprocess.run(
        ["bash", str(reproduce_dir / name), *arguments],
        cwd=repo_root.parent,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def read_calls(call_log: Path) -> list[list[str]]:
    return [
        record.split("\0")[:-1]
        for record in call_log.read_text(encoding="utf-8").split("\x1f")
        if record
    ]


def test_help_exits_before_external_commands(
    fake_repo: tuple[Path, Path, Path],
) -> None:
    repo_root, reproduce_dir, call_log = fake_repo
    for name in SCRIPT_NAMES:
        result = run_script(repo_root, reproduce_dir, name, "--help")
        assert result.returncode == 0
        assert "usage:" in result.stdout

    assert not call_log.exists()


def test_scripts_run_exact_documented_commands_from_repository_root(
    fake_repo: tuple[Path, Path, Path],
) -> None:
    repo_root, reproduce_dir, call_log = fake_repo
    for name in SCRIPT_NAMES:
        result = run_script(repo_root, reproduce_dir, name)
        assert result.returncode == 0, result.stderr

    calls = read_calls(call_log)
    assert [call[0] for call in calls] == [
        "git",
        "mkdir",
        "uv",
        "curl",
        "uv",
        "uv",
        "uv",
    ]
    assert all(call[1:3] == [str(repo_root), ""] for call in calls)
    assert all(call[3:CALL_FIELDS] == UNSET_PARITY for call in calls[:-1])
    assert calls[-1][3:CALL_FIELDS] == [
        "1",
        ".cache/mvanet/Model_80.pth",
        "models/mvanet/vendor/MVANet",
        ".cache/mvanet/converted",
        ".cache/mvanet/natural_forest.jpg",
        ".cache/mvanet/parity.json",
    ]
    assert [call[CALL_FIELDS:] for call in calls] == [
        ["submodule", "update", "--init", "models/mvanet/vendor/MVANet"],
        ["-p", ".cache/mvanet"],
        [
            "run",
            "--package",
            "mvanet",
            "--extra",
            "download",
            "gdown",
            "--id",
            "1_gabQXOF03MfXnf3EWDK1d_8wKiOemOv",
            "-O",
            ".cache/mvanet/Model_80.pth",
        ],
        [
            "-L",
            "https://upload.wikimedia.org/wikipedia/commons/a/af/Image_of_a_forest.jpg",
            "-o",
            ".cache/mvanet/natural_forest.jpg",
        ],
        [
            "run",
            "--package",
            "mvanet",
            "models/mvanet/scripts/convert_original_checkpoint.py",
            "--checkpoint",
            "DIS5K",
            "--source-checkpoint",
            ".cache/mvanet/Model_80.pth",
            "--output-dir",
            ".cache/mvanet/converted",
        ],
        [
            "run",
            "--package",
            "mvanet",
            "models/mvanet/scripts/smoke_from_pretrained.py",
            "--model-path",
            ".cache/mvanet/converted",
        ],
        [
            "run",
            "--package",
            "mvanet",
            "--with",
            "pytest",
            "--with",
            "ttach==0.0.3",
            "pytest",
            "models/mvanet/tests/vendor_parity",
            "-m",
            "vendor_parity",
            "-q",
        ],
    ]


@pytest.mark.parametrize("script_name", SCRIPT_NAMES)
def test_scripts_reject_arguments_before_external_commands(
    fake_repo: tuple[Path, Path, Path], script_name: str
) -> None:
    repo_root, reproduce_dir, call_log = fake_repo
    result = run_script(repo_root, reproduce_dir, script_name, "unexpected")

    assert result.returncode == 2
    assert "accepts no arguments" in result.stderr
    assert not call_log.exists()
