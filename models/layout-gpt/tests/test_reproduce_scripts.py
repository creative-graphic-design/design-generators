import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
CASES = [
    (
        "get-assets.sh",
        "git",
        ["submodule", "update", "--init", "vendor/layout-gpt"],
        [],
    ),
    (
        "generate-references.sh",
        "uv",
        [
            "run",
            "--package",
            "layout-gpt",
            "models/layout-gpt/scripts/generate_vendor_golden.py",
            "--output",
            ".cache/layout-gpt/vendor-golden.json",
        ],
        [],
    ),
    (
        "save-prompt-configuration.sh",
        "uv",
        [
            "run",
            "--package",
            "layout-gpt",
            "models/layout-gpt/scripts/save_prompt_config.py",
            "--path",
            ".cache/layout-gpt/prompt-config",
        ],
        [],
    ),
    (
        "smoke-test-loading.sh",
        "uv",
        [
            "run",
            "--package",
            "layout-gpt",
            "models/layout-gpt/scripts/smoke_from_pretrained.py",
            "--path",
            ".cache/layout-gpt/prompt-config",
        ],
        [],
    ),
    (
        "run-parity-checks.sh",
        "uv",
        [
            "run",
            "--package",
            "layout-gpt",
            "pytest",
            "models/layout-gpt/tests/vendor_parity",
            "-m",
            "vendor_parity",
        ],
        [],
    ),
    (
        "generate-references.sh",
        "uv",
        [
            "run",
            "--package",
            "layout-gpt",
            "models/layout-gpt/scripts/generate_vendor_golden.py",
            "--output",
            ".cache/layout-gpt/vendor-golden.json",
            "--vendor-root",
            "vendor/custom-layout-gpt",
        ],
        ["--vendor-root", "vendor/custom-layout-gpt"],
    ),
]


@pytest.mark.parametrize(
    ("script_name", "executable", "arguments", "script_arguments"), CASES
)
def test_reproduce_script_forwards_original_command(
    tmp_path: Path,
    script_name: str,
    executable: str,
    arguments: list[str],
    script_arguments: list[str],
) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    call_log = tmp_path / "call.log"
    fake_command = fake_bin / executable
    fake_command.write_text(
        '#!/usr/bin/env bash\nprintf \'%s\\n\' "$PWD" "$@" > "$CALL_LOG"\n',
        encoding="utf-8",
    )
    fake_command.chmod(0o755)
    environment = os.environ | {
        "CALL_LOG": str(call_log),
        "CUDA_VISIBLE_DEVICES": "",
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
    }

    subprocess.run(
        [
            "bash",
            str(ROOT / "models" / "layout-gpt" / "reproduce" / script_name),
            *script_arguments,
        ],
        check=True,
        cwd=tmp_path,
        env=environment,
    )

    assert call_log.read_text(encoding="utf-8").splitlines() == [
        str(ROOT),
        *arguments,
    ]
