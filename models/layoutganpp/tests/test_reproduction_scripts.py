from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

import pytest

MODEL_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = MODEL_DIR.parents[1]
CACHE_DIR = REPO_ROOT / ".cache"


EXPECTED_COMMANDS = {
    "get-assets.sh": [
        [
            "uv",
            "run",
            "--package",
            "layoutganpp",
            "models/layoutganpp/scripts/download_original_weights.py",
            "--output-dir",
            ".cache/layoutganpp/original",
            "--dataset",
            "all",
        ]
    ],
    "generate-references.sh": [
        [
            "uv",
            "run",
            "--package",
            "layoutganpp",
            "models/layoutganpp/scripts/generate_reference.py",
            "--vendor-dir",
            "vendor/const-layout",
            "--checkpoint",
            ".cache/layoutganpp/original/layoutganpp_rico.pth.tar",
            "--output",
            ".cache/layoutganpp/fixtures/rico/reference_seed0.pt",
            "--seed",
            "0",
            "--batch-size",
            "3",
        ],
        [
            "uv",
            "run",
            "--package",
            "layoutganpp",
            "models/layoutganpp/scripts/generate_reference.py",
            "--vendor-dir",
            "vendor/const-layout",
            "--checkpoint",
            ".cache/layoutganpp/original/layoutganpp_publaynet.pth.tar",
            "--output",
            ".cache/layoutganpp/fixtures/publaynet/reference_seed0.pt",
            "--seed",
            "0",
            "--batch-size",
            "3",
        ],
        [
            "uv",
            "run",
            "--package",
            "layoutganpp",
            "models/layoutganpp/scripts/generate_reference.py",
            "--vendor-dir",
            "vendor/const-layout",
            "--checkpoint",
            ".cache/layoutganpp/original/layoutganpp_magazine.pth.tar",
            "--output",
            ".cache/layoutganpp/fixtures/magazine/reference_seed0.pt",
            "--seed",
            "0",
            "--batch-size",
            "3",
        ],
    ],
    "convert-checkpoints.sh": [
        [
            "uv",
            "run",
            "--package",
            "layoutganpp",
            "models/layoutganpp/scripts/convert_original_checkpoint.py",
            "--input-checkpoint",
            ".cache/layoutganpp/original/layoutganpp_rico.pth.tar",
            "--output-dir",
            ".cache/layoutganpp/converted/layoutganpp-rico",
        ],
        [
            "uv",
            "run",
            "--package",
            "layoutganpp",
            "models/layoutganpp/scripts/convert_original_checkpoint.py",
            "--input-checkpoint",
            ".cache/layoutganpp/original/layoutganpp_publaynet.pth.tar",
            "--output-dir",
            ".cache/layoutganpp/converted/layoutganpp-publaynet",
        ],
        [
            "uv",
            "run",
            "--package",
            "layoutganpp",
            "models/layoutganpp/scripts/convert_original_checkpoint.py",
            "--input-checkpoint",
            ".cache/layoutganpp/original/layoutganpp_magazine.pth.tar",
            "--output-dir",
            ".cache/layoutganpp/converted/layoutganpp-magazine",
        ],
    ],
    "smoke-test-loading.sh": [
        [
            "uv",
            "run",
            "--package",
            "layoutganpp",
            "models/layoutganpp/scripts/smoke_from_pretrained.py",
            "--path",
            ".cache/layoutganpp/converted/layoutganpp-rico",
            "--path",
            ".cache/layoutganpp/converted/layoutganpp-publaynet",
            "--path",
            ".cache/layoutganpp/converted/layoutganpp-magazine",
        ]
    ],
    "run-parity-checks.sh": [
        [
            "uv",
            "run",
            "--package",
            "layoutganpp",
            "--with",
            "pytest",
            "pytest",
            "models/layoutganpp/tests/vendor_parity",
            "-m",
            "vendor_parity",
            "-q",
        ]
    ],
}


def _commands(script: Path) -> list[list[str]]:
    commands = []
    pending = ""
    for line in script.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not pending and not stripped.startswith("uv run "):
            continue
        if not stripped or stripped.startswith("#") or stripped == "set -Eeuo pipefail":
            continue
        continuation = stripped.endswith("\\")
        command_line = stripped.removesuffix("\\") if continuation else stripped
        pending = f"{pending} {command_line}".strip()
        if continuation:
            continue
        commands.append(shlex.split(pending))
        pending = ""

    assert not pending
    return commands


@pytest.mark.parametrize(
    ("script_name", "expected"), EXPECTED_COMMANDS.items(), ids=EXPECTED_COMMANDS
)
def test_reproduction_wrappers_preserve_original_commands(script_name, expected):
    script = MODEL_DIR / "reproduce" / script_name

    assert script.is_file()
    assert script.resolve().is_relative_to(MODEL_DIR.resolve())
    assert _commands(script) == expected


def test_reproduction_guide_calls_each_runnable_wrapper():
    guide = (MODEL_DIR / "REPRODUCING.md").read_text(encoding="utf-8")
    expected_sections = [
        "Get Assets",
        "Check Data",
        "Generate References",
        "Convert Checkpoints",
        "Smoke-Test Loading",
        "Run Parity Checks",
    ]
    sections = {}
    current = None
    for line in guide.splitlines():
        if line.startswith("## "):
            current = line.removeprefix("## ")
            sections[current] = []
        elif current is not None:
            sections[current].append(line)

    assert list(sections) == [
        "Prerequisites",
        *expected_sections,
        "Results and Limitations",
    ]
    for section, script in {
        "Get Assets": "get-assets.sh",
        "Generate References": "generate-references.sh",
        "Convert Checkpoints": "convert-checkpoints.sh",
        "Smoke-Test Loading": "smoke-test-loading.sh",
        "Run Parity Checks": "run-parity-checks.sh",
    }.items():
        gpu_arg = ' "$GPU_ID"' if script.startswith(("generate", "run-parity")) else ""
        bash_fences = [
            "\n".join(body)
            for language, body in _fenced_blocks(sections[section])
            if language == "bash"
        ]

        assert bash_fences == [f"bash models/layoutganpp/reproduce/{script}{gpu_arg}"]

    check_data = "\n".join(sections["Check Data"])
    assert "Not applicable:" in check_data
    assert "does not require a local dataset" in check_data
    assert not _fenced_blocks(sections["Check Data"])


def _fenced_blocks(lines: list[str]) -> list[tuple[str, list[str]]]:
    blocks = []
    opening = None
    body = []
    for line in lines:
        if line.startswith("```"):
            if opening is None:
                opening = line.removeprefix("```")
                body = []
            else:
                blocks.append((opening, body))
                opening = None
        elif opening is not None:
            body.append(line)

    assert opening is None
    return blocks


def test_gpu_wrappers_validate_arguments_and_forward_the_selected_device():
    capture = CACHE_DIR / "layoutganpp" / "reproduction-script-tests" / "devices"
    capture.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ | {
        "GPU_CAPTURE": str(capture),
        "BASH_FUNC_uv%%": '() { set -euo pipefail; printf "%s\\n" "$CUDA_VISIBLE_DEVICES" >> "$GPU_CAPTURE"; }',
    }
    cases = ((), ("",), ("0,1",), ("0", "1"), ("--help",), ("7",))
    for script_name, calls in {
        "generate-references.sh": 3,
        "run-parity-checks.sh": 1,
    }.items():
        for arguments in cases:
            capture.write_text("")
            command = [
                "bash",
                "models/layoutganpp/reproduce/" + script_name,
                *arguments,
            ]
            result = subprocess.run(command, cwd=REPO_ROOT, env=environment)
            assert result.returncode == (0 if arguments in {("--help",), ("7",)} else 2)
            assert capture.read_text().splitlines() == (
                ["7"] * calls if arguments == ("7",) else []
            )
