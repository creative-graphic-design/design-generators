import json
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


def test_crello_data_workflow_reuses_existing_checker(
    tmp_path: Path,
) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_bash = fake_bin / "bash"
    fake_bash.write_text(
        "#!/usr/bin/env python3\n"
        "import json\n"
        "import os\n"
        "import sys\n"
        "with open(os.environ['CAPTURE_FILE'], 'w', encoding='utf-8') as capture:\n"
        "    json.dump({'args': sys.argv[1:], 'cuda': os.environ['CUDA_VISIBLE_DEVICES']}, capture)\n",
        encoding="utf-8",
    )
    fake_bash.chmod(0o755)
    capture_file = tmp_path / "captured.json"
    encoder_state = str(tmp_path / "encoder state.bin")
    environment = {
        **os.environ,
        "CAPTURE_FILE": str(capture_file),
        "CUDA_VISIBLE_DEVICES": "test-device",
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
    }

    result = subprocess.run(
        [
            "/bin/bash",
            str(SCRIPTS / "check-data.sh"),
            "--workflow",
            "crello-data",
            encoder_state,
            "encoder-state-digest",
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        check=False,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(capture_file.read_text(encoding="utf-8")) == {
        "args": [
            "models/canvas-vae/scripts/check_crello_data.sh",
            encoder_state,
            "encoder-state-digest",
        ],
        "cuda": "",
    }
