from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest


REPO_ROOT = Path(__file__).parents[3]
REPRODUCE_DIR = REPO_ROOT / "models" / "posterllama" / "reproduce"
GUIDE_PATH = REPO_ROOT / "models" / "posterllama" / "REPRODUCING.md"
PARSER_SMOKE_TEXT = (
    '<svg width="360" height="504"><rect data-category="text" '
    'x="10" y="20" width="100" height="40"/></svg>'
)


@pytest.fixture
def fake_uv(tmp_path: Path) -> tuple[Path, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    capture = tmp_path / "uv-calls"
    uv = bin_dir / "uv"
    uv.write_text(
        "#!/usr/bin/env bash\n"
        "set -Eeuo pipefail\n"
        'printf \'%s\\n%s\\n%s\\n%s\\n%s\\n\' "$PWD" "${CUDA_VISIBLE_DEVICES-<unset>}" "${PARITY_REQUIRE-<unset>}" "${POSTERLLAMA_VENDOR_ROOT-<unset>}" "$#" >> "$UV_CAPTURE"\n'
        'printf \'%s\\n\' "$@" >> "$UV_CAPTURE"\n',
        encoding="utf-8",
    )
    uv.chmod(0o755)
    return bin_dir, capture


def _environment(bin_dir: Path, capture: Path) -> dict[str, str]:
    env = os.environ | {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "UV_CAPTURE": str(capture),
    }
    env.pop("PARITY_REQUIRE", None)
    env.pop("POSTERLLAMA_VENDOR_ROOT", None)
    return env


def _calls(capture: Path) -> list[tuple[str, str, str, str, list[str]]]:
    if not capture.exists():
        return []

    lines = capture.read_text(encoding="utf-8").splitlines()
    calls = []
    index = 0
    while index < len(lines):
        cwd, cuda_visible_devices, parity_require, vendor_root, argument_count = lines[
            index : index + 5
        ]
        index += 5
        count = int(argument_count)
        calls.append(
            (
                cwd,
                cuda_visible_devices,
                parity_require,
                vendor_root,
                lines[index : index + count],
            )
        )
        index += count

    return calls


def test_reproduction_guide_matches_wrapper_order_and_outputs() -> None:
    guide = GUIDE_PATH.read_text(encoding="utf-8")
    steps = [
        "Get Assets",
        "Check Data",
        "Generate References",
        "Convert Checkpoints",
        "Smoke-Test Loading",
        "Run Parity Checks",
    ]
    section_positions = [guide.index(f"## {step}") for step in steps]

    assert section_positions == sorted(section_positions)
    for step in steps:
        row = next(line for line in guide.splitlines() if line.startswith(f"| {step} "))
        availability = [cell.strip() for cell in row.strip("|").split("|")][1]
        if step == "Check Data":
            assert availability.startswith("Not applicable:")
        else:
            assert availability == "Runnable"

    for script_name in (
        "get-assets.sh",
        "generate-references.sh",
        "convert-checkpoints.sh",
        "smoke-test-loading.sh",
        "run-parity-checks.sh",
    ):
        assert f"bash models/posterllama/reproduce/{script_name}" in guide

    assert "nested Hub snapshot-cache path" in guide
    assert "tail -n 1" in guide
    assert "realpath" in guide
    assert "(1, 1, 4)" in guide
    assert "does not print the model type" in guide
    assert "does not run full-generation parity" in guide


@pytest.mark.parametrize(
    "script_name",
    [
        "get-assets.sh",
        "generate-references.sh",
        "convert-checkpoints.sh",
        "smoke-test-loading.sh",
        "run-parity-checks.sh",
    ],
)
def test_help_exits_without_starting_uv(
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
    assert _calls(capture) == []


@pytest.mark.parametrize(
    ("script_name", "arguments"),
    [
        ("get-assets.sh", ["--unexpected"]),
        ("get-assets.sh", ["--download", "extra"]),
        ("generate-references.sh", ["extra"]),
        ("convert-checkpoints.sh", ["extra"]),
        ("smoke-test-loading.sh", ["extra"]),
        ("run-parity-checks.sh", ["extra"]),
    ],
)
def test_invalid_arguments_exit_before_starting_uv(
    tmp_path: Path,
    fake_uv: tuple[Path, Path],
    script_name: str,
    arguments: list[str],
) -> None:
    bin_dir, capture = fake_uv
    result = subprocess.run(
        ["bash", str(REPRODUCE_DIR / script_name), *arguments],
        cwd=tmp_path,
        env=_environment(bin_dir, capture),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert _calls(capture) == []


@pytest.mark.parametrize(
    ("script_name", "arguments", "expected"),
    [
        (
            "get-assets.sh",
            [],
            [
                [
                    "run",
                    "--package",
                    "posterllama",
                    "models/posterllama/scripts/download_original_assets.py",
                ]
            ],
        ),
        (
            "get-assets.sh",
            ["--download"],
            [
                [
                    "run",
                    "--package",
                    "posterllama",
                    "models/posterllama/scripts/download_original_assets.py",
                    "--download",
                    "--cache-dir",
                    "./.cache/posterllama/original",
                ]
            ],
        ),
        (
            "generate-references.sh",
            [],
            [
                [
                    "run",
                    "--package",
                    "posterllama",
                    "models/posterllama/scripts/generate_prompt_parser_references.py",
                    "--source-root",
                    "./vendor/posterllama",
                    "--output-json",
                    "./.cache/posterllama/reference/prompt_parser.json",
                ]
            ],
        ),
        (
            "convert-checkpoints.sh",
            [],
            [
                [
                    "run",
                    "--package",
                    "posterllama",
                    "models/posterllama/scripts/convert_original_checkpoint.py",
                    "--checkpoint-path",
                    "./.cache/posterllama/original/pytorch_model.bin",
                    "--base-llm-path",
                    "./models/codeLlama-7b-hf",
                    "--output-dir",
                    "./.cache/posterllama/converted",
                    "--parser-smoke-text",
                    PARSER_SMOKE_TEXT,
                ]
            ],
        ),
        (
            "smoke-test-loading.sh",
            [],
            [
                [
                    "run",
                    "--package",
                    "posterllama",
                    "models/posterllama/scripts/smoke_from_pretrained.py",
                    "./.cache/posterllama/converted",
                ]
            ],
        ),
        (
            "run-parity-checks.sh",
            [],
            [
                [
                    "run",
                    "--package",
                    "posterllama",
                    "pytest",
                    "models/posterllama/tests",
                    "-m",
                    "not vendor_parity and not integration",
                ],
                [
                    "run",
                    "--package",
                    "posterllama",
                    "pytest",
                    "models/posterllama/tests/vendor_parity",
                    "-m",
                    "vendor_parity",
                ],
            ],
        ),
    ],
)
def test_wrappers_preserve_commands_and_repository_root(
    tmp_path: Path,
    fake_uv: tuple[Path, Path],
    script_name: str,
    arguments: list[str],
    expected: list[list[str]],
) -> None:
    bin_dir, capture = fake_uv
    result = subprocess.run(
        ["bash", str(REPRODUCE_DIR / script_name), *arguments],
        cwd=tmp_path,
        env=_environment(bin_dir, capture),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    calls = _calls(capture)
    assert [arguments for _, _, _, _, arguments in calls] == expected
    assert all(cwd == str(REPO_ROOT) for cwd, _, _, _, _ in calls)
    assert all(
        cuda_visible_devices == os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
        for _, cuda_visible_devices, _, _, _ in calls
    )
    if script_name == "run-parity-checks.sh":
        assert calls[0][2:4] == ("<unset>", "<unset>")
        assert calls[1][2:4] == ("1", "./vendor/posterllama")


def test_parity_wrapper_sets_only_the_existing_source_gate(
    tmp_path: Path, fake_uv: tuple[Path, Path]
) -> None:
    bin_dir, capture = fake_uv
    result = subprocess.run(
        ["bash", str(REPRODUCE_DIR / "run-parity-checks.sh")],
        cwd=tmp_path,
        env=_environment(bin_dir, capture) | {"PARITY_REQUIRE": "caller-value"},
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    calls = _calls(capture)
    assert calls[0][2] == "caller-value"
    assert calls[1][2:4] == ("1", "./vendor/posterllama")
