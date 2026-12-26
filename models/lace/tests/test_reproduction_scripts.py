from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import subprocess
from typing import TypedDict

import pytest


ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = ROOT / "models" / "lace" / "reproduce"
GUIDE_PATH = ROOT / "models" / "lace" / "REPRODUCING.md"


class RecordedCommand(TypedDict):
    name: str
    args: list[str]
    cwd: str
    cuda: str | None


@pytest.fixture
def recorder(tmp_path: Path) -> tuple[Path, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log_path = tmp_path / "commands.jsonl"
    body = """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
entry = {"name": Path(sys.argv[0]).name, "args": sys.argv[1:], "cwd": os.getcwd(), "cuda": os.getenv("CUDA_VISIBLE_DEVICES")}
path = Path(os.environ["LACE_REPRO_LOG"])
with path.open("a", encoding="utf-8") as stream:
    stream.write(json.dumps(entry) + "\\n")
if entry["name"] == "uv" and os.getenv("FAIL_FIRST_UV"):
    if sum(json.loads(line)["name"] == "uv" for line in path.read_text().splitlines()) == 1:
        raise SystemExit(17)
"""
    for name in ("git", "rm", "uv"):
        executable = bin_dir / name
        executable.write_text(body, encoding="utf-8")
        executable.chmod(0o755)

    return bin_dir, log_path


def _run(
    tmp_path: Path,
    recorder: tuple[Path, Path],
    script: str,
    *args: str,
    fail_first_uv: bool = False,
) -> subprocess.CompletedProcess[str]:
    bin_dir, log_path = recorder
    env = os.environ | {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "LACE_REPRO_LOG": str(log_path),
    }
    env.pop("FAIL_FIRST_UV", None)
    if fail_first_uv:
        env["FAIL_FIRST_UV"] = "1"

    return subprocess.run(
        ["bash", str(SCRIPT_DIR / script), *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _calls(recorder: tuple[Path, Path]) -> list[RecordedCommand]:
    return [
        json.loads(line)
        for line in recorder[1].read_text(encoding="utf-8").splitlines()
    ]


def _assert_uv(call: RecordedCommand, expected: str) -> None:
    assert call["args"] == shlex.split(expected)


def test_guide_uses_reproduction_wrappers_in_order() -> None:
    text = GUIDE_PATH.read_text(encoding="utf-8")
    commands = [
        block.partition("\n```")[0].strip() for block in text.split("```bash\n")[1:]
    ]

    assert commands == [
        "bash models/lace/reproduce/get-assets.sh",
        'bash models/lace/reproduce/generate-references.sh "$GPU_ID"',
        "bash models/lace/reproduce/convert-checkpoints.sh",
        'bash models/lace/reproduce/smoke-test-loading.sh "$GPU_ID"',
        'bash models/lace/reproduce/run-parity-checks.sh "$GPU_ID"',
    ]


def test_help_exits_before_setup_or_commands(
    tmp_path: Path, recorder: tuple[Path, Path]
) -> None:
    for script in (
        "get-assets.sh",
        "generate-references.sh",
        "run-parity-checks.sh",
        "convert-checkpoints.sh",
        "smoke-test-loading.sh",
    ):
        result = _run(tmp_path, recorder, script, "--help")

        assert result.returncode == 0
        assert result.stdout.startswith("usage:")
    assert not recorder[1].exists()


def test_get_assets_preserves_source_and_archive_commands_from_repo_root(
    tmp_path: Path, recorder: tuple[Path, Path]
) -> None:
    result = _run(tmp_path, recorder, "get-assets.sh")

    assert result.returncode == 0
    calls = _calls(recorder)
    assert [call["name"] for call in calls] == ["git", "uv"]
    assert calls[0]["args"] == ["submodule", "update", "--init", "vendor/lace"]
    _assert_uv(
        calls[1],
        "run --package lace models/lace/scripts/download_vendor_assets.py "
        "--output-dir .cache/lace/original --filename model.tar.gz --extract",
    )
    assert all(call["cwd"] == str(ROOT) for call in calls)


def test_generate_references_keeps_both_metadata_commands_and_gpu(
    tmp_path: Path, recorder: tuple[Path, Path]
) -> None:
    result = _run(tmp_path, recorder, "generate-references.sh", "GPU-0")

    assert result.returncode == 0
    calls = _calls(recorder)
    assert [call["cuda"] for call in calls] == ["GPU-0", "GPU-0"]
    _assert_uv(
        calls[0],
        "run --package lace models/lace/scripts/generate_reference.py "
        "--dataset publaynet --checkpoint .cache/lace/original/model/publaynet_best.pt "
        "--output-dir .cache/lace/reference/publaynet --seed 123",
    )
    _assert_uv(
        calls[1],
        "run --package lace models/lace/scripts/generate_reference.py "
        "--dataset rico25 --checkpoint .cache/lace/original/model/rico25_best.pt "
        "--output-dir .cache/lace/reference/rico25 --seed 123",
    )


def test_convert_checkpoints_keeps_cleanup_order_and_arguments(
    tmp_path: Path, recorder: tuple[Path, Path]
) -> None:
    result = _run(tmp_path, recorder, "convert-checkpoints.sh")

    assert result.returncode == 0
    calls = _calls(recorder)
    assert [call["name"] for call in calls] == ["rm", "uv", "uv"]
    assert calls[0]["args"] == [
        "-rf",
        ".cache/lace/converted/lace-publaynet",
        ".cache/lace/converted/lace-rico25",
    ]
    for call, dataset in zip(calls[1:], ("publaynet", "rico25"), strict=True):
        _assert_uv(
            call,
            f"run --package lace models/lace/scripts/convert_checkpoint.py "
            f"--dataset {dataset} --checkpoint .cache/lace/original/model/{dataset}_best.pt "
            f"--output .cache/lace/converted/lace-{dataset}",
        )

    recorder[1].unlink()
    failed = _run(tmp_path, recorder, "convert-checkpoints.sh", fail_first_uv=True)
    assert failed.returncode == 17
    assert [call["name"] for call in _calls(recorder)] == ["rm", "uv"]


def test_smoke_test_keeps_both_paths_and_cuda_device(
    tmp_path: Path, recorder: tuple[Path, Path]
) -> None:
    result = _run(tmp_path, recorder, "smoke-test-loading.sh", "1")

    assert result.returncode == 0
    call = _calls(recorder)[0]
    assert call["cuda"] == "1"
    _assert_uv(
        call,
        "run --package lace models/lace/scripts/smoke_from_pretrained.py "
        "--path .cache/lace/converted/lace-publaynet "
        "--path .cache/lace/converted/lace-rico25 --device cuda",
    )


def test_parity_keeps_module_markers_and_flags(
    tmp_path: Path, recorder: tuple[Path, Path]
) -> None:
    result = _run(tmp_path, recorder, "run-parity-checks.sh", "0")

    assert result.returncode == 0
    call = _calls(recorder)[0]
    assert call["cuda"] == "0"
    _assert_uv(
        call,
        "run --package lace --with pytest pytest models/lace/tests/vendor_parity/"
        "test_lace_parity.py -m vendor_parity -vv -rs",
    )


@pytest.mark.parametrize(
    "script",
    ["generate-references.sh", "run-parity-checks.sh", "smoke-test-loading.sh"],
)
@pytest.mark.parametrize("device", [None, "", "0,1"])
def test_gpu_steps_require_one_device_before_commands(
    tmp_path: Path,
    recorder: tuple[Path, Path],
    script: str,
    device: str | None,
) -> None:
    args = () if device is None else (device,)
    result = _run(tmp_path, recorder, script, *args)

    assert result.returncode == 2
    assert "exactly one CUDA device" in result.stderr
    assert not recorder[1].exists()
