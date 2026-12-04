from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

REPRODUCE_DIR = Path(__file__).resolve().parents[1] / "reproduce"
FIXTURE_BIN = Path(__file__).parent / "fixtures" / "reproduce" / "bin"
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def _run_script(
    script_name: str,
    arguments: tuple[str, ...],
    cuda: str,
    tmp_path: Path,
) -> tuple[list[str], str | None, str | None, str]:
    log_path = tmp_path / f"{script_name}.json"
    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": cuda,
            "DLT_REPRODUCE_LOG": str(log_path),
            "PATH": f"{FIXTURE_BIN}{os.pathsep}{environment['PATH']}",
        }
    )
    environment.pop("PARITY_REQUIRE", None)
    completed = subprocess.run(
        ["bash", str(REPRODUCE_DIR / script_name), *arguments],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    observed = json.loads(completed.stdout)
    return (
        observed["args"],
        observed["cuda"],
        observed["parity"],
        observed["cwd"],
    )


def test_help_exits_before_running_commands(tmp_path: Path) -> None:
    for script_name in (
        "generate-references.sh",
        "convert-checkpoints.sh",
        "smoke-test-loading.sh",
        "run-parity-checks.sh",
    ):
        log_path = tmp_path / f"{script_name}.json"
        environment = os.environ.copy()
        environment.update(
            {
                "CUDA_VISIBLE_DEVICES": "",
                "DLT_REPRODUCE_LOG": str(log_path),
                "PATH": f"{FIXTURE_BIN}{os.pathsep}{environment['PATH']}",
            }
        )
        completed = subprocess.run(
            ["bash", str(REPRODUCE_DIR / script_name), "--help"],
            cwd=tmp_path,
            env=environment,
            check=True,
            capture_output=True,
            text=True,
        )

        assert "usage:" in completed.stdout
        assert not log_path.exists()


def test_scripts_preserve_commands_and_environment(tmp_path: Path) -> None:
    expected = [
        (
            "generate-references.sh",
            (),
            [
                "run",
                "--locked",
                "--package",
                "dlt",
                "--extra",
                "vendor",
                "models/dlt/scripts/generate_vendor_reference.py",
                "--config",
                "vendor/dlt/dlt/configs/remote/dlt_publaynet_config.py",
                "--workdir",
                "dlt-publaynet",
                "--epoch",
                "799",
                "--condition",
                "all",
                "--output-metadata",
                ".cache/dlt/reference/publaynet-all.json",
            ],
            "7",
            None,
        ),
        (
            "convert-checkpoints.sh",
            (),
            [
                "run",
                "--locked",
                "--package",
                "dlt",
                "models/dlt/scripts/convert_original_checkpoint.py",
                "--dataset",
                "publaynet",
                "--checkpoint-dir",
                ".cache/dlt/original/checkpoint-799",
                "--output-dir",
                ".cache/dlt/converted/publaynet",
            ],
            "",
            None,
        ),
        (
            "smoke-test-loading.sh",
            (),
            [
                "run",
                "--locked",
                "--package",
                "dlt",
                "models/dlt/scripts/smoke_from_pretrained.py",
                "--path",
                ".cache/dlt/converted/publaynet",
            ],
            "",
            None,
        ),
        (
            "run-parity-checks.sh",
            (),
            [
                "run",
                "--locked",
                "--package",
                "dlt",
                "--extra",
                "vendor",
                "pytest",
                "models/dlt/tests/vendor_parity",
                "-m",
                "vendor_parity",
            ],
            "7",
            "1",
        ),
    ]

    for script_name, arguments, command, cuda, parity in expected:
        assert _run_script(script_name, arguments, cuda, tmp_path) == (
            command,
            cuda,
            parity,
            str(REPOSITORY_ROOT),
        )
