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
    environment: dict[str, str] = {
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


def test_crello_model_workflow_forwards_fixture_arguments(
    tmp_path: Path,
) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'python3 -c \'import json, os, sys; capture = open(os.environ["CAPTURE_FILE"], "a", encoding="utf-8"); capture.write(json.dumps(sys.argv[1:]) + "\\n"); capture.close()\' "$@"\n',
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)
    capture_file = tmp_path / "captured.jsonl"
    fixture_values = (
        "https://huggingface.co/datasets/example/crello/tree/main/fixture",
        "posterior-array-digest",
        "manifest-digest",
    )
    environment: dict[str, str] = {
        **os.environ,
        "CAPTURE_FILE": str(capture_file),
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
    }
    for name in (
        "CRELLO_FIXTURE_HUB_LOCATION",
        "CRELLO_FIXTURE_ARRAY_SHA256",
        "CRELLO_FIXTURE_MANIFEST_SHA256",
    ):
        environment.pop(name, "")

    command: list[str] = [
        "/bin/bash",
        str(SCRIPTS / "run-parity-checks.sh"),
        "--workflow",
        "crello-model",
    ]
    command.extend(fixture_values)
    result = subprocess.run(
        command,
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        check=False,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    calls = [
        json.loads(line)
        for line in capture_file.read_text(encoding="utf-8").splitlines()
    ]
    assert calls == [
        [
            "run",
            "--package",
            "canvas-vae",
            "--extra",
            "convert",
            "models/canvas-vae/scripts/compare_crello_training.py",
            "s0",
            "--data-dir",
            ".cache/canvas-vae/crello/original-run-1/document",
            "--report-dir",
            ".cache/canvas-vae/reference/crello-model",
        ],
        [
            "run",
            "--package",
            "canvas-vae",
            "--extra",
            "convert",
            "models/canvas-vae/scripts/compare_crello_training.py",
            "run",
            "--data-dir",
            ".cache/canvas-vae/crello/package-run-1",
            "--fixture-hub-location",
            fixture_values[0],
            "--fixture-array-sha256",
            fixture_values[1],
            "--fixture-manifest-sha256",
            fixture_values[2],
            "--report-dir",
            ".cache/canvas-vae/reference/crello-model",
        ],
        [
            "run",
            "--package",
            "canvas-vae",
            "--extra",
            "training",
            "--extra",
            "convert",
            "--with",
            "pytest",
            "pytest",
            "models/canvas-vae/tests/vendor_parity/test_canvas_vae_crello_training_parity.py",
            "-m",
            "vendor_parity and training",
            "-k",
            "crello_s0_s3",
            "-rs",
        ],
    ]


def test_rico_workflow_refuses_fixture_arguments(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\n: > "$CAPTURE_FILE"\n',
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)
    capture_file = tmp_path / "captured.jsonl"
    environment: dict[str, str] = {
        **os.environ,
        "CAPTURE_FILE": str(capture_file),
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
    }

    result = subprocess.run(
        [
            "/bin/bash",
            str(SCRIPTS / "run-parity-checks.sh"),
            "--workflow",
            "rico",
            "unexpected-fixture-value",
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        check=False,
        text=True,
    )

    assert result.returncode == 2
    assert "RICO does not accept fixture arguments." in result.stderr
    assert not capture_file.exists()


@pytest.mark.parametrize(
    ("fixture_values", "message"),
    [
        ([], "Crello requires fixture tree URL, array SHA-256, and manifest SHA-256."),
        (
            ["fixture-tree"],
            "Crello requires fixture tree URL, array SHA-256, and manifest SHA-256.",
        ),
        (
            ["fixture-tree", "array-digest"],
            "Crello requires fixture tree URL, array SHA-256, and manifest SHA-256.",
        ),
        (
            ["", "array-digest", "manifest-digest"],
            "Crello requires a fixture tree URL.",
        ),
        (
            ["fixture-tree", "", "manifest-digest"],
            "Crello requires a fixture array SHA-256.",
        ),
        (
            ["fixture-tree", "array-digest", ""],
            "Crello requires a fixture manifest SHA-256.",
        ),
    ],
)
def test_crello_model_workflow_refuses_missing_fixture_values(
    tmp_path: Path,
    fixture_values: list[str],
    message: str,
) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'python3 -c \'import json, os, sys; capture = open(os.environ["CAPTURE_FILE"], "a", encoding="utf-8"); capture.write(json.dumps(sys.argv[1:]) + "\\n"); capture.close()\' "$@"\n',
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)
    capture_file = tmp_path / "captured.jsonl"
    environment: dict[str, str] = {
        **os.environ,
        "CAPTURE_FILE": str(capture_file),
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
    }
    for name in (
        "CRELLO_FIXTURE_HUB_LOCATION",
        "CRELLO_FIXTURE_ARRAY_SHA256",
        "CRELLO_FIXTURE_MANIFEST_SHA256",
    ):
        environment.pop(name, "")

    command: list[str] = [
        "/bin/bash",
        str(SCRIPTS / "run-parity-checks.sh"),
        "--workflow",
        "crello-model",
    ]
    command.extend(fixture_values)
    result = subprocess.run(
        command,
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        check=False,
        text=True,
    )

    assert result.returncode == 2
    assert message in result.stderr
    assert not capture_file.exists()
