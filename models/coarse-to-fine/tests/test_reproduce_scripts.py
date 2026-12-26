import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
REPRODUCE_DIR = REPO_ROOT / "models" / "coarse-to-fine" / "reproduce"
SCRIPTS = (
    "get-assets.sh",
    "generate-references.sh",
    "convert-checkpoints.sh",
    "smoke-test-loading.sh",
    "run-parity-checks.sh",
)
FAKE_UV = """#!/usr/bin/env bash
set -Eeuo pipefail
printf '%s\\t%s' "$PWD" "${CUDA_VISIBLE_DEVICES-}" >> "$UV_LOG"
printf '\\t%s' "$@" >> "$UV_LOG"
printf '\\n' >> "$UV_LOG"
if [[ "${UV_FAIL_AFTER:-}" == 1 ]]; then
  exit 17
fi
"""


def _run_script(
    tmp_path: Path,
    script_name: str,
    *arguments: str,
    fail_after: bool = False,
    visible_devices: str = "",
) -> tuple[subprocess.CompletedProcess[str], list[list[str]]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    fake_uv = bin_dir / "uv"
    fake_uv.write_text(FAKE_UV, encoding="utf-8")
    fake_uv.chmod(0o755)
    log_path = tmp_path / "uv.log"
    log_path.unlink(missing_ok=True)
    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": visible_devices,
            "PATH": f"{bin_dir}{os.pathsep}{environment['PATH']}",
            "UV_LOG": str(log_path),
        }
    )
    if fail_after:
        environment["UV_FAIL_AFTER"] = "1"

    result = subprocess.run(
        ["bash", str(REPRODUCE_DIR / script_name), *arguments],
        cwd=tmp_path,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    calls = (
        [line.split("\t") for line in log_path.read_text(encoding="utf-8").splitlines()]
        if log_path.exists()
        else []
    )
    return result, calls


@pytest.mark.parametrize("script_name", SCRIPTS)
def test_help_does_not_call_uv(tmp_path: Path, script_name: str) -> None:
    result, calls = _run_script(tmp_path, script_name, "--help")

    assert result.returncode == 0
    assert "usage:" in result.stdout
    if script_name in {"generate-references.sh", "run-parity-checks.sh"}:
        assert '"$GPU_ID"' in result.stdout
    assert calls == []


def test_reference_script_preserves_dataset_sweep_and_selected_device(
    tmp_path: Path,
) -> None:
    result, calls = _run_script(tmp_path, "generate-references.sh", "GPU-UUID")

    assert result.returncode == 0
    assert [call[1] for call in calls] == ["GPU-UUID", "GPU-UUID"]
    assert all(call[0] == str(REPO_ROOT) for call in calls)
    for call, dataset, source in zip(
        calls,
        ("rico25", "publaynet"),
        ("rico", "publaynet"),
        strict=True,
    ):
        assert call[2:] == [
            "run",
            "--package",
            "coarse-to-fine",
            "--extra",
            "vendor",
            "models/coarse-to-fine/scripts/export_reference.py",
            "--dataset",
            dataset,
            "--checkpoint",
            f".cache/coarse-to-fine/original/ckpts/{source}/checkpoint.pth.tar",
            "--seed",
            "0",
            "--batch-size",
            "2",
            "--output-dir",
            f".cache/coarse-to-fine/reference/{dataset}",
        ]


def test_checkpoint_and_loading_scripts_cover_both_datasets(tmp_path: Path) -> None:
    conversion, conversion_calls = _run_script(tmp_path, "convert-checkpoints.sh")
    loading, loading_calls = _run_script(tmp_path, "smoke-test-loading.sh")

    assert conversion.returncode == loading.returncode == 0
    assert [call[call.index("--dataset") + 1] for call in conversion_calls] == [
        "rico25",
        "publaynet",
    ]
    assert [call[call.index("--checkpoint") + 1] for call in conversion_calls] == [
        ".cache/coarse-to-fine/original/ckpts/rico/checkpoint.pth.tar",
        ".cache/coarse-to-fine/original/ckpts/publaynet/checkpoint.pth.tar",
    ]
    assert loading_calls[0][0] == str(REPO_ROOT)
    assert loading_calls[0].count("--path") == 2
    assert loading_calls[0][-4:] == [
        "--path",
        ".cache/coarse-to-fine/converted/rico25",
        "--path",
        ".cache/coarse-to-fine/converted/publaynet",
    ]


def test_asset_and_parity_scripts_keep_their_package_commands(tmp_path: Path) -> None:
    assets, asset_calls = _run_script(tmp_path, "get-assets.sh")
    parity, parity_calls = _run_script(tmp_path, "run-parity-checks.sh", "GPU-UUID")

    assert assets.returncode == parity.returncode == 0
    assert asset_calls[0][2:] == [
        "run",
        "--package",
        "coarse-to-fine",
        "models/coarse-to-fine/scripts/download_original.py",
        "--output-dir",
        ".cache/coarse-to-fine/original",
    ]
    assert parity_calls[0][0:2] == [str(REPO_ROOT), "GPU-UUID"]
    assert parity_calls[0][2:] == [
        "run",
        "--package",
        "coarse-to-fine",
        "--with",
        "pytest",
        "pytest",
        "models/coarse-to-fine/tests/vendor_parity",
        "-m",
        "vendor_parity",
        "-q",
    ]


def test_reference_script_stops_when_a_runner_fails(tmp_path: Path) -> None:
    result, calls = _run_script(
        tmp_path,
        "generate-references.sh",
        "0",
        fail_after=True,
    )

    assert result.returncode == 17
    assert len(calls) == 1


@pytest.mark.parametrize(
    "script_name", ("generate-references.sh", "run-parity-checks.sh")
)
def test_gpu_scripts_require_one_device_argument(
    tmp_path: Path, script_name: str
) -> None:
    result, calls = _run_script(tmp_path, script_name, visible_devices="0")

    assert result.returncode == 2
    assert "GPU_ID" in result.stderr
    assert calls == []
