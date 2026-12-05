import os
import subprocess
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "reproduce"
SCRIPT_NAMES = (
    "get-assets.sh",
    "check-data.sh",
    "generate-references.sh",
    "convert-checkpoints.sh",
    "smoke-test-loading.sh",
    "run-parity-checks.sh",
)


@pytest.mark.parametrize("name", SCRIPT_NAMES)
def test_reproduction_script_help_is_safe(name: str, tmp_path: Path) -> None:
    fake_uv = tmp_path / "uv"
    fake_uv.write_text("#!/usr/bin/env bash\nexit 99\n", encoding="utf-8")
    fake_uv.chmod(0o755)
    environment = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
    }
    script = SCRIPTS / name

    result = subprocess.run(
        ["bash", str(script), "--help"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        check=False,
        text=True,
    )

    assert result.returncode == 0
    assert f"models/canvas-vae/reproduce/{name}" in result.stdout
