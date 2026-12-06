"""Check that reproduction script help does not start package runners."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest

REPRODUCE_PATH = Path(__file__).resolve().parents[1] / "reproduce"
SCRIPT_NAMES = (
    "get-assets.sh",
    "generate-references.sh",
    "convert-checkpoints.sh",
    "smoke-test-loading.sh",
    "run-parity-checks.sh",
)


@pytest.fixture
def failing_uv_path(tmp_path: Path) -> Path:
    """Provide a uv command that fails if a help path reaches the runner."""
    uv_path = tmp_path / "uv"
    uv_path.write_text(
        "#!/usr/bin/env bash\nprintf '%s\\n' 'unexpected uv invocation' >&2\nexit 99\n",
        encoding="utf-8",
    )
    uv_path.chmod(0o755)

    return tmp_path


@pytest.mark.parametrize("script_name", SCRIPT_NAMES)
def test_reproduction_help_exits_before_uv(
    script_name: str,
    failing_uv_path: Path,
    tmp_path: Path,
) -> None:
    """Keep help available without assets, a GPU, or package execution."""
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join((str(failing_uv_path), env["PATH"]))
    env["CUDA_VISIBLE_DEVICES"] = ""
    script_path = REPRODUCE_PATH / script_name
    result = subprocess.run(
        ["bash", str(script_path), "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        check=False,
        text=True,
    )

    assert result.returncode == 0
    assert result.stdout.startswith("Usage:")
    assert "unexpected uv invocation" not in result.stderr
