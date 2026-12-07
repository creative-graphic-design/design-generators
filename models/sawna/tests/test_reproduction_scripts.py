from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
PARITY_SCRIPT = REPO_ROOT / "models" / "sawna" / "reproduce" / "run-parity-checks.sh"


def _fake_uv(tmp_path: Path) -> tuple[dict[str, str], Path]:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir(parents=True)
    call_log = tmp_path / "uv-call.txt"
    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'printf \'%s\\n\' "${CUDA_VISIBLE_DEVICES-}" "${PARITY_REQUIRE-}" '
        '"${SAWNA_PARITY_OUTPUT_DIR-}" "$@" > "$UV_CALL_LOG"\n',
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    environment = os.environ.copy()
    environment["PATH"] = f"{fake_bin}{os.pathsep}{environment['PATH']}"
    environment["UV_CALL_LOG"] = str(call_log)
    environment["CUDA_VISIBLE_DEVICES"] = "ambient-device"
    environment["SAWNA_PARITY_OUTPUT_DIR"] = ".cache/sawna/test-run"
    environment.pop("PARITY_REQUIRE", None)
    return environment, call_log


def test_parity_wrapper_sets_device_and_runs_the_existing_acceptance_command(
    tmp_path: Path,
) -> None:
    environment, call_log = _fake_uv(tmp_path)
    result = subprocess.run(
        ["bash", str(PARITY_SCRIPT), "4"],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert call_log.read_text(encoding="utf-8").splitlines() == [
        "4",
        "1",
        ".cache/sawna/test-run",
        "run",
        "--package",
        "sawna",
        "--locked",
        "--with",
        "pytest==9.1.1",
        "--with",
        "pytest-cov==7.1.0",
        "python",
        "-m",
        "pytest",
        "models/sawna/tests/vendor_parity/test_sawna_parity.py",
        "-q",
    ]


def test_parity_wrapper_help_does_not_run_uv(tmp_path: Path) -> None:
    environment, call_log = _fake_uv(tmp_path)
    result = subprocess.run(
        ["bash", str(PARITY_SCRIPT), "--help"],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "GPU_ID" in result.stdout
    assert not call_log.exists()


@pytest.mark.parametrize(
    "arguments",
    [[], [""], ["0,1"], ["0", "1"], ["--help", "0"]],
)
def test_parity_wrapper_rejects_invalid_device_arguments(
    tmp_path: Path,
    arguments: list[str],
) -> None:
    environment, call_log = _fake_uv(tmp_path)
    result = subprocess.run(
        ["bash", str(PARITY_SCRIPT), *arguments],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "GPU_ID" in result.stderr
    assert not call_log.exists()
