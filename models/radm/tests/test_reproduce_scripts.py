from __future__ import annotations

import os
from pathlib import Path
import subprocess
import uuid

import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
REPRODUCE_DIR = REPOSITORY_ROOT / "models" / "radm" / "reproduce"
SCRIPT_NAMES = (
    "get-assets.sh",
    "generate-references.sh",
    "convert-checkpoints.sh",
    "smoke-test-loading.sh",
    "run-parity-checks.sh",
)
EXPECTED_COMMANDS = {
    "get-assets.sh": (
        "run --package radm models/radm/scripts/inspect_original_checkpoint.py "
        "--checkpoint .cache/radm/original/radm_cgl.pth"
    ),
    "generate-references.sh": (
        "run --package radm models/radm/scripts/generate_reference_outputs.py "
        "--vendor-root ./vendor/radm --checkpoint .cache/radm/original/radm_cgl.pth "
        "--dataset-root .cache/radm/data/cgl "
        "--text-feature-root .cache/radm/text_features/cgl "
        "--output-dir .cache/radm/reference/cgl --seed 1 --device cuda:0"
    ),
    "convert-checkpoints.sh": (
        "run --package radm models/radm/scripts/convert_original_checkpoint.py "
        "--checkpoint .cache/radm/original/radm_cgl.pth --dataset-name cgl "
        "--output-dir .cache/radm/converted/cgl"
    ),
    "smoke-test-loading.sh": (
        "run --package radm models/radm/scripts/smoke_from_pretrained.py "
        "--path .cache/radm/converted/cgl"
    ),
    "run-parity-checks.sh": (
        "run --package radm --with pytest pytest models/radm/tests/vendor_parity -m vendor_parity -rs"
    ),
}
GPU_ARGUMENTS = {
    "generate-references.sh": "4",
    "run-parity-checks.sh": "6",
}


@pytest.fixture
def fake_uv() -> tuple[Path, Path]:
    test_dir = (
        REPOSITORY_ROOT / ".cache" / "radm" / "reproduce-tests" / uuid.uuid4().hex
    )
    bin_dir = test_dir / "bin"
    bin_dir.mkdir(parents=True)
    capture = test_dir / "uv-capture"
    uv = bin_dir / "uv"
    uv.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'mkdir -p "$(dirname -- "$UV_CAPTURE")"\n'
        'printf \'%s\\n\' "$PWD" > "$UV_CAPTURE.cwd"\n'
        'printf \'%s\\n\' "${CUDA_VISIBLE_DEVICES-<unset>}" > "$UV_CAPTURE.cuda"\n'
        'printf \'%s\\n\' "${PARITY_REQUIRE-<unset>}" > "$UV_CAPTURE.parity"\n'
        'printf \'%s\\n\' "${RADM_ORIGINAL_CHECKPOINT-<unset>}" > "$UV_CAPTURE.checkpoint"\n'
        'printf \'%s\\n\' "${RADM_REFERENCE_DIR-<unset>}" > "$UV_CAPTURE.reference"\n'
        'printf \'%s\\n\' "${RADM_VENDOR_ROOT-<unset>}" > "$UV_CAPTURE.vendor"\n'
        'printf \'%s\\n\' "$@" > "$UV_CAPTURE.args"\n',
        encoding="utf-8",
    )
    uv.chmod(0o755)
    return bin_dir, capture


def _environment(bin_dir: Path, capture: Path, **extra: str) -> dict[str, str]:
    environment = os.environ.copy()
    environment.update(
        {
            "PATH": f"{bin_dir}{os.pathsep}{environment['PATH']}",
            "UV_CAPTURE": str(capture),
            "CUDA_VISIBLE_DEVICES": "ambient-device-must-not-win",
        }
    )
    for key in (
        "GPU_ID",
        "PARITY_REQUIRE",
        "RADM_ORIGINAL_CHECKPOINT",
        "RADM_REFERENCE_DIR",
        "RADM_VENDOR_ROOT",
    ):
        environment.pop(key, None)
    environment.update(extra)
    return environment


def _run_script(
    script_name: str,
    arguments: tuple[str, ...],
    bin_dir: Path,
    capture: Path,
    **extra: str,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(REPRODUCE_DIR / script_name), *arguments],
        cwd=REPOSITORY_ROOT.parent,
        env=_environment(bin_dir, capture, **extra),
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("script_name", SCRIPT_NAMES)
def test_help_exits_before_starting_uv(
    script_name: str, fake_uv: tuple[Path, Path]
) -> None:
    bin_dir, capture = fake_uv

    result = _run_script(script_name, ("--help",), bin_dir, capture)

    assert result.returncode == 0
    assert "usage:" in result.stdout
    assert not capture.with_suffix(".args").exists()


@pytest.mark.parametrize("script_name", tuple(EXPECTED_COMMANDS))
def test_wrappers_preserve_commands_and_repository_root(
    script_name: str,
    fake_uv: tuple[Path, Path],
) -> None:
    bin_dir, capture = fake_uv
    arguments = (GPU_ARGUMENTS[script_name],) if script_name in GPU_ARGUMENTS else ()

    result = _run_script(script_name, arguments, bin_dir, capture)

    assert result.returncode == 0, result.stderr
    assert capture.with_suffix(".args").read_text().splitlines() == (
        EXPECTED_COMMANDS[script_name].split()
    )
    assert capture.with_suffix(".cwd").read_text().strip() == str(REPOSITORY_ROOT)
    if script_name in GPU_ARGUMENTS:
        assert (
            capture.with_suffix(".cuda").read_text().strip()
            == GPU_ARGUMENTS[script_name]
        )
    else:
        assert (
            capture.with_suffix(".cuda").read_text().strip()
            == "ambient-device-must-not-win"
        )


def test_heavy_parity_requires_the_existing_local_inputs(
    fake_uv: tuple[Path, Path],
) -> None:
    bin_dir, capture = fake_uv

    result = _run_script(
        "run-parity-checks.sh",
        ("2",),
        bin_dir,
        capture,
        PARITY_REQUIRE="1",
    )

    assert result.returncode == 0, result.stderr
    assert capture.with_suffix(".cuda").read_text().strip() == "2"
    assert capture.with_suffix(".parity").read_text().strip() == "1"
    assert (
        capture.with_suffix(".checkpoint").read_text().strip()
        == ".cache/radm/original/radm_cgl.pth"
    )
    assert (
        capture.with_suffix(".reference").read_text().strip()
        == ".cache/radm/reference/cgl"
    )
    assert capture.with_suffix(".vendor").read_text().strip() == "./vendor/radm"
    assert capture.with_suffix(".args").read_text().splitlines() == (
        EXPECTED_COMMANDS["run-parity-checks.sh"].replace(" -rs", "").split()
    )


@pytest.mark.parametrize(
    "script_name", ("generate-references.sh", "run-parity-checks.sh")
)
@pytest.mark.parametrize("arguments", ((), ("",), ("0,1",), ("0", "1")))
def test_gpu_wrappers_reject_invalid_device_arguments(
    script_name: str,
    arguments: tuple[str, ...],
    fake_uv: tuple[Path, Path],
) -> None:
    bin_dir, capture = fake_uv

    result = _run_script(script_name, arguments, bin_dir, capture, GPU_ID="9")

    assert result.returncode == 2
    assert "exactly one CUDA device" in result.stderr
    assert not capture.with_suffix(".args").exists()
