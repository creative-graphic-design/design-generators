from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
REPRODUCE_DIR = REPOSITORY_ROOT / "models" / "smarttext" / "reproduce"
FAKE_ROOT = REPOSITORY_ROOT / ".cache" / "smarttext" / "reproduction-tests"
FAKE_COMMAND = """#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

record = {
    "command": Path(sys.argv[0]).name,
    "arguments": sys.argv[1:],
    "cwd": os.getcwd(),
    "environment": {
        name: os.environ.get(name)
        for name in (
            "CUDA_VISIBLE_DEVICES",
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
        )
    },
    "stdin": sys.stdin.read(),
}
with open(os.environ["SMARTTEXT_COMMAND_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps(record) + chr(10))
"""

EXPECTED_COMMANDS = {
    "get-assets.sh": [
        "run",
        "--package",
        "smarttext",
        "--extra",
        "download",
        "models/smarttext/scripts/download_original_assets.py",
        "--output-dir",
        ".cache/smarttext/original",
        "--download",
    ],
    "generate-references.sh": [
        "run",
        "--package",
        "smarttext",
        "--extra",
        "vendor",
        "models/smarttext/scripts/generate_reference_outputs.py",
        "--vendor-dir",
        "vendor/smarttext",
        "--smt-checkpoint",
        ".cache/smarttext/original/SMT.pth",
        "--basnet-checkpoint",
        ".cache/smarttext/original/gdi-basnet.pth",
        "--image-dir",
        "vendor/smarttext/test_data/SMT",
        "--font",
        "vendor/smarttext/test_data/Fonts/verdanab.ttf",
        "--output-dir",
        ".cache/smarttext/references",
        "--seed",
        "0",
        "--max-images",
        "3",
    ],
    "convert-checkpoints.sh": [
        "run",
        "--package",
        "smarttext",
        "--extra",
        "convert",
        "models/smarttext/scripts/convert_original_checkpoint.py",
        "--smt-checkpoint",
        ".cache/smarttext/original/SMT.pth",
        "--basnet-checkpoint",
        ".cache/smarttext/original/gdi-basnet.pth",
        "--output-dir",
        ".cache/smarttext/converted/smarttext-smt",
    ],
    "smoke-test-loading.sh": [
        "run",
        "--package",
        "smarttext",
        "models/smarttext/scripts/smoke_from_pretrained.py",
        "--checkpoint-dir",
        ".cache/smarttext/converted/smarttext-smt",
    ],
    "run-parity-checks.sh": [
        "run",
        "--package",
        "smarttext",
        "--extra",
        "vendor",
        "--with",
        "pytest",
        "--with",
        "pytest-cov",
        "pytest",
        "models/smarttext/tests/vendor_parity",
        "-m",
        "vendor_parity",
        "--no-cov",
    ],
}
GPU_SCRIPTS = {"generate-references.sh", "run-parity-checks.sh"}


def _install_fake_commands(tmp_path: Path) -> tuple[Path, Path]:
    fake_root = FAKE_ROOT / f"{os.getpid()}-{tmp_path.name}"
    fake_bin = fake_root / "bin"
    fake_bin.mkdir(parents=True)
    command_log = fake_root / "commands.jsonl"
    for command in ("uv", "sha256sum"):
        command_path = fake_bin / command
        command_path.write_text(FAKE_COMMAND, encoding="utf-8")
        command_path.chmod(0o755)
    return fake_bin, command_log


def _run_wrapper(
    tmp_path: Path, script_name: str, *arguments: str
) -> tuple[subprocess.CompletedProcess[str], Path]:
    fake_bin, command_log = _install_fake_commands(tmp_path)
    environment = os.environ.copy()
    environment.update(
        {
            "PATH": os.pathsep.join((str(fake_bin), environment["PATH"])),
            "SMARTTEXT_COMMAND_LOG": str(command_log),
            "CUDA_VISIBLE_DEVICES": "caller-device",
            "OPENBLAS_NUM_THREADS": "caller-openblas",
            "OMP_NUM_THREADS": "caller-omp",
            "MKL_NUM_THREADS": "caller-mkl",
        }
    )
    result = subprocess.run(
        ["bash", str(REPRODUCE_DIR / script_name), *arguments],
        cwd=fake_bin.parent,
        env=environment,
        capture_output=True,
        check=False,
        text=True,
    )
    return result, command_log


@pytest.mark.parametrize("script_name", EXPECTED_COMMANDS)
def test_reproduction_help_exits_before_commands(
    script_name: str, tmp_path: Path
) -> None:
    result, command_log = _run_wrapper(tmp_path, script_name, "--help")

    assert result.returncode == 0
    assert result.stdout.startswith("usage: bash models/smarttext/reproduce/")
    assert not command_log.exists()


@pytest.mark.parametrize("script_name", sorted(GPU_SCRIPTS))
@pytest.mark.parametrize("arguments", [(), ("",), ("0,1",), ("0", "1")])
def test_gpu_wrappers_reject_invalid_device_arguments(
    script_name: str, arguments: tuple[str, ...], tmp_path: Path
) -> None:
    result, command_log = _run_wrapper(tmp_path, script_name, *arguments)

    assert result.returncode == 2
    assert "exactly one non-empty CUDA device" in result.stderr
    assert not command_log.exists()


@pytest.mark.parametrize("script_name", EXPECTED_COMMANDS)
def test_reproduction_wrappers_preserve_commands_and_environment(
    script_name: str, tmp_path: Path
) -> None:
    arguments = ("7",) if script_name in GPU_SCRIPTS else ()
    result, command_log = _run_wrapper(tmp_path, script_name, *arguments)

    assert result.returncode == 0, result.stderr
    records = [json.loads(row) for row in command_log.read_text().splitlines()]
    assert records[0]["command"] == "uv"
    assert records[0]["arguments"] == EXPECTED_COMMANDS[script_name]
    assert records[0]["cwd"] == str(REPOSITORY_ROOT)
    if script_name in GPU_SCRIPTS:
        assert records[0]["environment"] == {
            "CUDA_VISIBLE_DEVICES": "7",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
    else:
        assert records[0]["environment"] == {
            "CUDA_VISIBLE_DEVICES": "caller-device",
            "OPENBLAS_NUM_THREADS": "caller-openblas",
            "OMP_NUM_THREADS": "caller-omp",
            "MKL_NUM_THREADS": "caller-mkl",
        }
    if script_name == "get-assets.sh":
        assert records[1]["command"] == "sha256sum"
        assert records[1]["arguments"] == ["-c"]
        assert records[1]["cwd"] == str(REPOSITORY_ROOT)
        assert "SMT.pth" in records[1]["stdin"]
        assert "gdi-basnet.pth" in records[1]["stdin"]
        assert len(records) == 2
    else:
        assert len(records) == 1
