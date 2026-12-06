from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).parents[3]
REPRODUCE_DIR = REPO_ROOT / "models" / "housegan" / "reproduce"
SCRIPT_NAMES = [
    "get-assets.sh",
    "generate-references.sh",
    "convert-checkpoints.sh",
    "smoke-test-loading.sh",
    "run-parity-checks.sh",
]


@pytest.fixture
def fake_uv(tmp_path: Path) -> tuple[Path, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    capture = tmp_path / "uv-capture"
    uv = bin_dir / "uv"
    uv.write_text(
        "#!/usr/bin/env bash\n"
        'printf \'%s\\n\' "$PWD" > "${UV_CAPTURE}.cwd"\n'
        'printf \'%s\\n\' "$CUDA_VISIBLE_DEVICES" > "${UV_CAPTURE}.cuda"\n'
        'printf \'%s\\n\' "${PARITY_REQUIRE-<unset>}" > "${UV_CAPTURE}.parity"\n'
        'printf \'%s\\n\' "$@" > "${UV_CAPTURE}.args"\n',
        encoding="utf-8",
    )
    uv.chmod(0o755)
    return bin_dir, capture


def _environment(bin_dir: Path, capture: Path, **extra: str) -> dict[str, str]:
    env = os.environ | {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "UV_CAPTURE": str(capture),
        "CUDA_VISIBLE_DEVICES": "",
    }
    env.pop("GPU_ID", None)
    env.pop("PARITY_REQUIRE", None)
    env.update(extra)
    return env


@pytest.mark.parametrize("script_name", SCRIPT_NAMES)
def test_help_exits_before_starting_uv(
    tmp_path: Path, fake_uv: tuple[Path, Path], script_name: str
) -> None:
    bin_dir, capture = fake_uv
    result = subprocess.run(
        ["bash", str(REPRODUCE_DIR / script_name), "--help"],
        cwd=tmp_path,
        env=_environment(bin_dir, capture),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "usage:" in result.stdout
    assert not capture.with_suffix(".args").exists()


@pytest.mark.parametrize(
    ("script_name", "runner", "expected_parity"),
    [
        ("generate-references.sh", "generate_reference_outputs.py", "<unset>"),
        ("run-parity-checks.sh", "pytest", "1"),
    ],
)
def test_gpu_wrappers_select_device_and_run_from_repository_root(
    tmp_path: Path,
    fake_uv: tuple[Path, Path],
    script_name: str,
    runner: str,
    expected_parity: str,
) -> None:
    bin_dir, capture = fake_uv
    result = subprocess.run(
        ["bash", str(REPRODUCE_DIR / script_name), "3"],
        cwd=tmp_path,
        env=_environment(bin_dir, capture),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert any(
        runner in argument
        for argument in capture.with_suffix(".args").read_text().splitlines()
    )
    assert capture.with_suffix(".cwd").read_text().strip() == str(REPO_ROOT)
    assert capture.with_suffix(".cuda").read_text().strip() == "3"
    assert capture.with_suffix(".parity").read_text().strip() == expected_parity


@pytest.mark.parametrize(
    ("script_name", "arguments"),
    [
        (script_name, arguments)
        for script_name in ["generate-references.sh", "run-parity-checks.sh"]
        for arguments in [[], [""], ["0,1"]]
    ],
    ids=[
        f"{script_name}-{case}"
        for script_name in ["generate-references.sh", "run-parity-checks.sh"]
        for case in ["missing", "empty", "multiple"]
    ],
)
def test_gpu_wrappers_reject_invalid_device_arguments_before_uv(
    tmp_path: Path,
    fake_uv: tuple[Path, Path],
    script_name: str,
    arguments: list[str],
) -> None:
    bin_dir, capture = fake_uv
    result = subprocess.run(
        ["bash", str(REPRODUCE_DIR / script_name), *arguments],
        cwd=tmp_path,
        env=_environment(bin_dir, capture, GPU_ID="3"),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "Pass one CUDA device index" in result.stderr
    assert not capture.with_suffix(".args").exists()
