from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parents[3]
REPRODUCE_DIR = REPO_ROOT / "models" / "collage-diffusion" / "reproduce"


@pytest.fixture
def fake_uv(tmp_path: Path) -> tuple[Path, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    capture = tmp_path / "uv-capture.json"
    uv = bin_dir / "uv"
    uv.write_text(
        "#!/usr/bin/env python3\n"
        "import json\n"
        "import os\n"
        "import sys\n"
        "from pathlib import Path\n"
        "capture = Path(os.environ['UV_CAPTURE'])\n"
        "calls = json.loads(capture.read_text()) if capture.exists() else []\n"
        "calls.append({'args': sys.argv[1:], 'cwd': os.getcwd()})\n"
        "capture.write_text(json.dumps(calls))\n",
        encoding="utf-8",
    )
    uv.chmod(0o755)
    return bin_dir, capture


def _environment(bin_dir: Path, capture: Path) -> dict[str, str]:
    environment = os.environ | {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "UV_CAPTURE": str(capture),
        "CUDA_VISIBLE_DEVICES": "",
        "UV_SYSTEM_CERTS": "1",
        "UV_PYTHON": "3.11",
    }
    return environment


@pytest.mark.parametrize(
    ("script_name", "expected_args"),
    [
        (
            "get-assets.sh",
            [
                "run",
                "--package",
                "collage-diffusion",
                "python",
                "-c",
                "\nfrom huggingface_hub import snapshot_download\n\n"
                "snapshot_download(\n"
                '    repo_id="creative-graphic-design/collage-diffusion",\n'
                '    repo_type="model",\n'
                '    allow_patterns="source-assets/**",\n'
                '    local_dir=".cache/collage-diffusion",\n'
                ")\n",
            ],
        ),
        (
            "smoke-test-loading.sh",
            [
                "run",
                "--package",
                "collage-diffusion",
                "python",
                "-c",
                "\nfrom diffusers import EulerAncestralDiscreteScheduler\n"
                "from collage_diffusion import CollageDiffusionPipeline\n\n"
                'base = "sd2-community/stable-diffusion-2-1-base"\n'
                'revision = "4e63672c03103b6c636b8fb4119ba982469b2955"\n'
                "scheduler = EulerAncestralDiscreteScheduler.from_pretrained(\n"
                '    base, subfolder="scheduler", revision=revision\n'
                ")\n"
                "pipe = CollageDiffusionPipeline.from_pretrained(\n"
                "    base, revision=revision, scheduler=scheduler\n"
                ")\n"
                "print(type(pipe).__name__)\n",
            ],
        ),
    ],
)
def test_single_command_wrappers_preserve_arguments_and_run_from_repository_root(
    tmp_path: Path,
    fake_uv: tuple[Path, Path],
    script_name: str,
    expected_args: list[str],
) -> None:
    bin_dir, capture = fake_uv
    result = subprocess.run(
        ["bash", str(REPRODUCE_DIR / script_name)],
        cwd=tmp_path,
        env=_environment(bin_dir, capture),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(capture.read_text()) == [
        {"args": expected_args, "cwd": str(REPO_ROOT)}
    ]


def test_parity_wrapper_preserves_all_commands_and_order(
    tmp_path: Path, fake_uv: tuple[Path, Path]
) -> None:
    bin_dir, capture = fake_uv
    result = subprocess.run(
        ["bash", str(REPRODUCE_DIR / "run-parity-checks.sh")],
        cwd=tmp_path,
        env=_environment(bin_dir, capture),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(capture.read_text()) == [
        {
            "args": [
                "run",
                "--package",
                "collage-diffusion",
                "--with",
                "pytest",
                "--with",
                "pytest-cov",
                "pytest",
                "models/collage-diffusion/tests",
                "-m",
                "not vendor_parity and not integration",
                "--cov=collage_diffusion",
                "--cov-report=term-missing",
            ],
            "cwd": str(REPO_ROOT),
        },
    ]


@pytest.mark.parametrize(
    "script_name",
    ["get-assets.sh", "smoke-test-loading.sh", "run-parity-checks.sh"],
)
def test_wrappers_reject_arguments_before_starting_uv(
    tmp_path: Path, fake_uv: tuple[Path, Path], script_name: str
) -> None:
    bin_dir, capture = fake_uv
    result = subprocess.run(
        ["bash", str(REPRODUCE_DIR / script_name), "unexpected"],
        cwd=tmp_path,
        env=_environment(bin_dir, capture),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "accepts no arguments" in result.stderr
    assert not capture.exists()


def test_guide_calls_each_runnable_wrapper_without_raw_commands() -> None:
    guide = (REPRODUCE_DIR.parent / "REPRODUCING.md").read_text(encoding="utf-8")

    for script_name in [
        "get-assets.sh",
        "smoke-test-loading.sh",
        "run-parity-checks.sh",
    ]:
        assert f"bash models/collage-diffusion/reproduce/{script_name}" in guide
    assert "uv sync --package " not in guide
    assert "uv run --package " not in guide
    assert "pytest models/collage-diffusion/tests" not in guide
    assert "pre-commit run" not in guide
    assert "ty check models/collage-diffusion" not in guide
