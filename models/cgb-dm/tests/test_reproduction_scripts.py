from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
REPRODUCE_DIR = REPO_ROOT / "models" / "cgb-dm" / "reproduce"
FAKE_UV = REPO_ROOT / "models" / "cgb-dm" / "tests" / "fixtures" / "reproduce"


def _run_script(
    script_name: str,
    tmp_path: Path,
    *arguments: str,
    environment_overrides: dict[str, str] | None = None,
    script_path: Path | None = None,
) -> tuple[subprocess.CompletedProcess[str], Path]:
    log_path = tmp_path / "uv-record.txt"
    environment = os.environ.copy()
    environment.update(
        {
            "PATH": f"{FAKE_UV}{os.pathsep}{environment['PATH']}",
            "CGB_DM_UV_LOG": str(log_path),
            "CUDA_VISIBLE_DEVICES": "",
        }
    )
    if environment_overrides is not None:
        environment.update(environment_overrides)
    result = subprocess.run(
        ["bash", str(script_path or REPRODUCE_DIR / script_name), *arguments],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    return result, log_path


@pytest.mark.parametrize(
    ("script_name", "usage"),
    [
        (
            "get-assets.sh",
            "usage: bash models/cgb-dm/reproduce/get-assets.sh",
        ),
        (
            "generate-references.sh",
            "usage: GPU_ID=<device> bash models/cgb-dm/reproduce/generate-references.sh",
        ),
        (
            "convert-checkpoints.sh",
            "usage: bash models/cgb-dm/reproduce/convert-checkpoints.sh",
        ),
        (
            "smoke-test-loading.sh",
            "usage: bash models/cgb-dm/reproduce/smoke-test-loading.sh",
        ),
        (
            "run-parity-checks.sh",
            "usage: GPU_ID=<device> bash models/cgb-dm/reproduce/run-parity-checks.sh",
        ),
    ],
)
def test_reproduction_script_help_does_not_call_uv(
    script_name: str, usage: str, tmp_path: Path
) -> None:
    result, log_path = _run_script(script_name, tmp_path, "--help")

    assert result.returncode == 0
    assert result.stdout == f"{usage}\n"
    assert not log_path.exists()


def test_reproduction_scripts_preserve_the_documented_recipe(tmp_path: Path) -> None:
    isolated_repository = tmp_path / "isolated-checkpoint-repository"
    isolated_reproduce_dir = isolated_repository / "models" / "cgb-dm" / "reproduce"
    isolated_reproduce_dir.mkdir(parents=True)
    isolated_wrapper = isolated_reproduce_dir / "convert-checkpoints.sh"
    shutil.copyfile(REPRODUCE_DIR / "convert-checkpoints.sh", isolated_wrapper)

    checkpoint = (
        isolated_repository / ".cache" / "cgb-dm" / "checkpoints" / "example.ckpt"
    )
    worktree_checkpoint = (
        REPO_ROOT / ".cache" / "cgb-dm" / "checkpoints" / "example.ckpt"
    )
    assert isolated_repository != REPO_ROOT
    assert checkpoint.is_relative_to(isolated_repository / ".cache")
    assert not checkpoint.is_relative_to(REPO_ROOT / ".cache")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_text("fixture checkpoint", encoding="utf-8")

    runs = [
        _run_script("get-assets.sh", tmp_path),
        _run_script(
            "generate-references.sh",
            tmp_path,
            environment_overrides={"GPU_ID": "2"},
        ),
        _run_script(
            "convert-checkpoints.sh",
            isolated_repository,
            script_path=isolated_wrapper,
            environment_overrides={
                "CGB_DM_CHECKPOINT": str(tmp_path / "missing-override.ckpt"),
                "CGB_DM_UV_LOG": str(tmp_path / "uv-record.txt"),
            },
        ),
        _run_script("smoke-test-loading.sh", tmp_path),
        _run_script(
            "run-parity-checks.sh",
            tmp_path,
            environment_overrides={"GPU_ID": "1"},
        ),
    ]

    assert all(result.returncode == 0 for result, _ in runs)
    records = runs[-1][1].read_text(encoding="utf-8").split("\n---\n")
    records = [record for record in records if record.strip()]
    parsed = [record.splitlines() for record in records]
    calls = [row[-1].split("\t")[1:] for row in parsed]
    converter_call = calls[2]
    assert converter_call[converter_call.index("--checkpoint") + 1] == (
        ".cache/cgb-dm/checkpoints/example.ckpt"
    )
    assert checkpoint != worktree_checkpoint

    assert [row[0] for row in parsed] == [
        f"cwd={REPO_ROOT}",
        f"cwd={REPO_ROOT}",
        f"cwd={isolated_repository}",
        f"cwd={REPO_ROOT}",
        f"cwd={REPO_ROOT}",
    ]
    assert calls == [
        [
            "run",
            "--package",
            "cgb-dm",
            "models/cgb-dm/scripts/download_original_assets.py",
        ],
        [
            "run",
            "--package",
            "cgb-dm",
            "models/cgb-dm/scripts/generate_reference_outputs.py",
            "--dataset",
            "pku_posterlayout",
            "--data-root",
            ".cache/cgb-dm/datasets/pku/split",
            "--manifest-output",
            ".cache/cgb-dm/reference/pku_posterlayout_train_manifest.json",
        ],
        [
            "run",
            "--package",
            "cgb-dm",
            "models/cgb-dm/scripts/convert_training_checkpoint.py",
            "--checkpoint",
            ".cache/cgb-dm/checkpoints/example.ckpt",
            "--output-dir",
            ".cache/cgb-dm/converted/pku",
        ],
        [
            "run",
            "--package",
            "cgb-dm",
            "models/cgb-dm/scripts/smoke_from_pretrained.py",
            "--path",
            ".cache/cgb-dm/converted/pku",
        ],
        [
            "run",
            "--package",
            "cgb-dm",
            "--extra",
            "vendor",
            "--with",
            "pytz",
            "--with",
            "pytest",
            "pytest",
            "models/cgb-dm/tests/vendor_parity",
            "-m",
            "vendor_parity",
        ],
    ]
    assert [row[1] for row in parsed] == [
        "CUDA_VISIBLE_DEVICES=",
        "CUDA_VISIBLE_DEVICES=2",
        "CUDA_VISIBLE_DEVICES=",
        "CUDA_VISIBLE_DEVICES=",
        "CUDA_VISIBLE_DEVICES=1",
    ]
    assert parsed[1][2] == "GPU_ID=2"
    assert parsed[-1][2] == "GPU_ID=1"
    assert parsed[-1][3:6] == [
        "PARITY_REQUIRE=1",
        "CGB_DM_DATA_ROOT=.cache/cgb-dm/datasets/pku/split",
        "CGB_DM_VENDOR_ORDER_MANIFEST=.cache/cgb-dm/reference/pku_posterlayout_train_manifest.json",
    ]
