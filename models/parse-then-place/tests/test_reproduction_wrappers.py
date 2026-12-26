from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
WRAPPER_ROOT = REPO_ROOT / "models" / "parse-then-place" / "reproduce"
CACHE_ROOT = REPO_ROOT / ".cache" / "parse-then-place" / "wrapper-tests"
GUIDE_PATH = REPO_ROOT / "models" / "parse-then-place" / "REPRODUCING.md"


def test_guide_uses_reproduction_wrappers_in_workflow_order() -> None:
    text = GUIDE_PATH.read_text(encoding="utf-8")
    headings = (
        "Get Assets",
        "Check Data",
        "Generate References",
        "Convert Checkpoints",
        "Smoke-Test Loading",
        "Run Parity Checks",
    )
    positions = [text.index(f"## {heading}") for heading in headings]
    commands = [
        block.partition("\n```")[0].strip() for block in text.split("```bash\n")[1:]
    ]

    assert positions == sorted(positions)
    assert commands == [
        "bash models/parse-then-place/reproduce/get-assets.sh",
        'bash models/parse-then-place/reproduce/generate-references.sh "$GPU_ID"',
        "bash models/parse-then-place/reproduce/convert-checkpoints.sh",
        "bash models/parse-then-place/reproduce/smoke-test-loading.sh",
        'bash models/parse-then-place/reproduce/run-parity-checks.sh "$GPU_ID"',
    ]


def _invoke_wrapper(
    wrapper: str,
    args: tuple[str, ...],
    *,
    ambient_gpu: str | None = None,
) -> tuple[subprocess.CompletedProcess[str], list[str], str, list[str], str]:
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=CACHE_ROOT) as temp_dir:
        temp_root = Path(temp_dir)
        bin_dir = temp_root / "bin"
        bin_dir.mkdir(parents=True)
        args_file = temp_root / "uv-args"
        cuda_file = temp_root / "cuda-visible-devices"
        parse_env_file = temp_root / "parse-environment"
        cwd_file = temp_root / "working-directory"
        fake_uv = bin_dir / "uv"
        fake_uv.write_text(
            "#!/usr/bin/env bash\n"
            "set -Eeuo pipefail\n"
            'printf \'%s\\0\' "$@" > "$ARGS_FILE"\n'
            'printf \'%s\' "${CUDA_VISIBLE_DEVICES-<unset>}" > "$CUDA_FILE"\n'
            "printf '%s\\0' \"${PARSE_THEN_PLACE_ORIGINAL_ROOT-<unset>}\" "
            '"${PARSE_THEN_PLACE_REFERENCE_DIR-<unset>}" > "$PARSE_ENV_FILE"\n'
            'printf \'%s\' "$PWD" > "$PWD_FILE"\n',
            encoding="utf-8",
        )
        fake_uv.chmod(0o755)

        env = os.environ.copy()
        env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
        env["ARGS_FILE"] = str(args_file)
        env["CUDA_FILE"] = str(cuda_file)
        env["PARSE_ENV_FILE"] = str(parse_env_file)
        env["PWD_FILE"] = str(cwd_file)
        if ambient_gpu is None:
            env.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            env["CUDA_VISIBLE_DEVICES"] = ambient_gpu

        result = subprocess.run(
            ["bash", str(WRAPPER_ROOT / wrapper), *args],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        recorded_args = (
            args_file.read_bytes().decode().rstrip("\0").split("\0")
            if args_file.exists()
            else []
        )
        cuda_value = cuda_file.read_text(encoding="utf-8") if cuda_file.exists() else ""
        parse_environment = (
            parse_env_file.read_bytes().decode().rstrip("\0").split("\0")
            if parse_env_file.exists()
            else []
        )
        cwd_value = cwd_file.read_text(encoding="utf-8") if cwd_file.exists() else ""

    return result, recorded_args, cuda_value, parse_environment, cwd_value


@pytest.mark.parametrize(
    ("wrapper", "expected_args"),
    [
        (
            "get-assets.sh",
            [
                "run",
                "--package",
                "parse-then-place",
                "models/parse-then-place/scripts/download_original_assets.py",
                "--output-dir",
                ".cache/parse-then-place/assets",
            ],
        ),
        (
            "convert-checkpoints.sh",
            [
                "run",
                "--package",
                "parse-then-place",
                "models/parse-then-place/scripts/convert_original_checkpoint.py",
                "--original-root",
                ".cache/parse-then-place/assets",
                "--dataset-name",
                "rico",
                "--stage2-mode",
                "finetune",
                "--parser-state-path",
                ".cache/parse-then-place/assets/ckpt/rico/stage1/pytorch_model.bin",
                "--output-dir",
                ".cache/parse-then-place/converted/rico-finetune",
            ],
        ),
        (
            "smoke-test-loading.sh",
            [
                "run",
                "--package",
                "parse-then-place",
                "models/parse-then-place/scripts/smoke_from_pretrained.py",
                "--path",
                ".cache/parse-then-place/converted/rico-finetune",
            ],
        ),
    ],
)
def test_cpu_wrappers_forward_the_documented_commands(
    wrapper: str, expected_args: list[str]
) -> None:
    result, recorded_args, cuda_value, parse_environment, cwd_value = _invoke_wrapper(
        wrapper, ()
    )

    assert result.returncode == 0, result.stderr
    assert recorded_args == expected_args
    assert cuda_value == "<unset>"
    assert parse_environment == ["<unset>", "<unset>"]
    assert cwd_value == str(REPO_ROOT)


@pytest.mark.parametrize(
    ("wrapper", "expected_args"),
    [
        (
            "generate-references.sh",
            [
                "run",
                "--package",
                "parse-then-place",
                "models/parse-then-place/scripts/generate_reference_outputs.py",
                "--original-root",
                ".cache/parse-then-place/assets",
                "--dataset-name",
                "rico",
                "--stage2-mode",
                "finetune",
                "--seed",
                "42",
                "--num-examples",
                "1",
                "--output-dir",
                ".cache/parse-then-place/reference/rico-finetune",
            ],
        ),
        (
            "run-parity-checks.sh",
            [
                "run",
                "--package",
                "parse-then-place",
                "--with",
                "pytest",
                "pytest",
                "models/parse-then-place/tests/vendor_parity",
                "-m",
                "vendor_parity",
            ],
        ),
    ],
)
def test_gpu_wrappers_use_the_argument_and_forward_documented_commands(
    wrapper: str, expected_args: list[str]
) -> None:
    result, recorded_args, cuda_value, parse_environment, cwd_value = _invoke_wrapper(
        wrapper, ("4",), ambient_gpu="caller-selection"
    )

    assert result.returncode == 0, result.stderr
    assert recorded_args == expected_args
    assert cuda_value == "4"
    expected_parse_environment = (
        [
            ".cache/parse-then-place/assets",
            ".cache/parse-then-place/reference/rico-finetune",
        ]
        if wrapper == "run-parity-checks.sh"
        else ["<unset>", "<unset>"]
    )
    assert parse_environment == expected_parse_environment
    assert cwd_value == str(REPO_ROOT)


@pytest.mark.parametrize(
    ("wrapper", "args"),
    [
        ("generate-references.sh", ()),
        ("generate-references.sh", ("",)),
        ("generate-references.sh", ("0,1",)),
        ("generate-references.sh", ("0", "1")),
        ("run-parity-checks.sh", ()),
        ("run-parity-checks.sh", ("",)),
        ("run-parity-checks.sh", ("0,1",)),
        ("run-parity-checks.sh", ("0", "1")),
    ],
)
def test_gpu_wrappers_reject_invalid_argument_shapes(
    wrapper: str, args: tuple[str, ...]
) -> None:
    result, recorded_args, _, _, _ = _invoke_wrapper(wrapper, args)

    assert result.returncode == 2
    assert recorded_args == []


@pytest.mark.parametrize(
    "wrapper",
    [
        "get-assets.sh",
        "generate-references.sh",
        "convert-checkpoints.sh",
        "smoke-test-loading.sh",
        "run-parity-checks.sh",
    ],
)
def test_wrappers_show_help_without_running_uv(wrapper: str) -> None:
    result, recorded_args, _, _, _ = _invoke_wrapper(wrapper, ("--help",))

    assert result.returncode == 0
    assert "Usage:" in result.stdout
    assert recorded_args == []


@pytest.mark.parametrize(
    "wrapper",
    ["get-assets.sh", "convert-checkpoints.sh", "smoke-test-loading.sh"],
)
def test_cpu_wrappers_reject_arguments(wrapper: str) -> None:
    result, recorded_args, _, _, _ = _invoke_wrapper(wrapper, ("unexpected",))

    assert result.returncode == 2
    assert recorded_args == []
