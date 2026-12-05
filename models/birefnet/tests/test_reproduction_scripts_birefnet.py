from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
INPUTS_DIR = "/tmp/BiRefNet/parity inputs"
CONVERTED_ROOT = "/tmp/BiRefNet/converted checkpoints"
PARITY_OUTPUT = "/tmp/BiRefNet/parity results"
REPRODUCTION_SCRIPTS = (
    "get-assets.sh",
    "check-data.sh",
    "convert-checkpoints.sh",
    "smoke-test-loading.sh",
    "run-parity-checks.sh",
)
SCRIPT_ENVIRONMENT = {
    "CUDA_VISIBLE_DEVICES": "",
    "BIREFNET_INPUTS_DIR": INPUTS_DIR,
    "BIREFNET_CONVERTED_ROOT": CONVERTED_ROOT,
    "BIREFNET_PARITY_OUTPUT": PARITY_OUTPUT,
    "BIREFNET_VENDOR_REPO": "",
}
COMMANDS = {
    "get-assets.sh": [("git", ["submodule", "update", "--init", "vendor/birefnet"])],
    "check-data.sh": [
        (
            "uv",
            [
                "run",
                "--locked",
                "--package",
                "birefnet",
                "models/birefnet/scripts/create_parity_inputs.py",
                "--output-dir",
                INPUTS_DIR,
            ],
        )
    ],
    "convert-checkpoints.sh": [
        (
            "uv",
            [
                "run",
                "--locked",
                "--package",
                "birefnet",
                "--extra",
                "vendor",
                "models/birefnet/scripts/convert_checkpoints.py",
                "--checkpoint",
                "all",
                "--output-root",
                CONVERTED_ROOT,
            ],
        )
    ],
    "smoke-test-loading.sh": [
        (
            "uv",
            [
                "run",
                "--locked",
                "--package",
                "birefnet",
                "models/birefnet/scripts/smoke_all.py",
                "--converted-root",
                CONVERTED_ROOT,
            ],
        )
    ],
    "run-parity-checks.sh": [
        (
            "uv",
            [
                "run",
                "--locked",
                "--package",
                "birefnet",
                "--extra",
                "vendor",
                "--with",
                "pytest",
                "pytest",
                "models/birefnet/tests/vendor_parity",
                "-m",
                "vendor_parity",
                "-q",
            ],
        ),
        (
            "uv",
            [
                "run",
                "--locked",
                "--package",
                "birefnet",
                "--extra",
                "vendor",
                "--with",
                "pytest",
                "pytest",
                "models/birefnet/tests",
                "-m",
                "not vendor_parity",
                "-q",
            ],
        ),
    ],
}
COMMAND_STUB = """#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

record = {
    "tool": Path(sys.argv[0]).name,
    "arguments": sys.argv[1:],
    "cwd": os.getcwd(),
    "environment": {key: os.environ.get(key) for key in (
        "CUDA_VISIBLE_DEVICES", "BIREFNET_INPUTS_DIR", "BIREFNET_CONVERTED_ROOT",
        "BIREFNET_PARITY_OUTPUT", "BIREFNET_VENDOR_REPO"
    )},
}
with open(os.environ["COMMAND_LOG"], "a", encoding="utf-8") as log:
    json.dump(record, log)
    log.write("\\n")
"""


def run_script(tmp_path: Path, script_name: str, *arguments: str):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    command_log = tmp_path / "commands.jsonl"
    for command in ("git", "uv"):
        stub_path = fake_bin / command
        stub_path.write_text(COMMAND_STUB, encoding="utf-8")
        stub_path.chmod(0o755)

    environment = os.environ.copy()
    environment.update(SCRIPT_ENVIRONMENT)
    environment.update(
        {
            "COMMAND_LOG": str(command_log),
            "PATH": f"{fake_bin}{os.pathsep}{environment['PATH']}",
        }
    )
    script = REPOSITORY_ROOT / "models" / "birefnet" / "reproduce" / script_name
    bash = shutil.which("bash")
    assert bash is not None
    result = subprocess.run(
        [bash, str(script), *arguments],
        check=False,
        capture_output=True,
        cwd=REPOSITORY_ROOT,
        env=environment,
        text=True,
    )
    return result, command_log


@pytest.mark.parametrize("script_name", REPRODUCTION_SCRIPTS)
def test_reproduction_help_exits_before_external_commands(
    tmp_path: Path, script_name: str
) -> None:
    result, command_log = run_script(tmp_path, script_name, "--help")

    assert result.returncode == 0
    assert "usage:" in result.stdout
    assert not command_log.exists()


@pytest.mark.parametrize("script_name", REPRODUCTION_SCRIPTS)
def test_reproduction_normal_path_delegates_expected_commands(
    tmp_path: Path, script_name: str
) -> None:
    result, command_log = run_script(tmp_path, script_name)

    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in command_log.read_text().splitlines()]
    assert [(call["tool"], call["arguments"]) for call in calls] == COMMANDS[
        script_name
    ]
    assert all(call["cwd"] == str(REPOSITORY_ROOT) for call in calls)
    expected_environment = SCRIPT_ENVIRONMENT.copy()
    if script_name == "run-parity-checks.sh":
        expected_environment["BIREFNET_VENDOR_REPO"] = "vendor/birefnet"
    assert all(call["environment"] == expected_environment for call in calls)
