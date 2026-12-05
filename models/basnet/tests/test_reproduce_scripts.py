from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

REPRODUCE_DIR = Path(__file__).parents[1] / "reproduce"
SCRIPTS = (
    "get-assets.sh",
    "generate-references.sh",
    "convert-checkpoints.sh",
    "smoke-test-loading.sh",
    "run-parity-checks.sh",
)


@pytest.mark.parametrize("script_name", SCRIPTS)
def test_reproduction_script_help_is_safe_from_another_directory(
    tmp_path: Path, script_name: str
) -> None:
    result = subprocess.run(
        ["bash", str(REPRODUCE_DIR / script_name), "--help"],
        cwd=tmp_path,
        env=os.environ | {"CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        check=False,
        text=True,
    )

    assert result.returncode == 0
    assert "usage:" in result.stdout
    assert "models/basnet/reproduce/" in result.stdout


def test_generate_references_rejects_multiple_cuda_devices_before_running(
    tmp_path: Path,
) -> None:
    result = subprocess.run(
        ["bash", str(REPRODUCE_DIR / "generate-references.sh"), "0,1"],
        cwd=tmp_path,
        env=os.environ | {"CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        check=False,
        text=True,
    )

    assert result.returncode == 2
    assert (
        result.stderr.strip()
        == "Supply exactly one CUDA device via GPU_ID or the first argument."
    )


def test_generate_references_rejects_multiple_environment_devices_before_running(
    tmp_path: Path,
) -> None:
    result = subprocess.run(
        ["bash", str(REPRODUCE_DIR / "generate-references.sh")],
        cwd=tmp_path,
        env=os.environ | {"CUDA_VISIBLE_DEVICES": "", "GPU_ID": "0,1"},
        capture_output=True,
        check=False,
        text=True,
    )

    assert result.returncode == 2
    assert (
        result.stderr.strip()
        == "Supply exactly one CUDA device via GPU_ID or the first argument."
    )
