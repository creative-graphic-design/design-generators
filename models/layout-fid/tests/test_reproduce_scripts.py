from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import subprocess
from typing import TypedDict

import pytest


ROOT = Path(__file__).resolve().parents[3]
REPRODUCE_DIR = ROOT / "models" / "layout-fid" / "reproduce"


class RecordedCall(TypedDict):
    args: list[str]
    cwd: str
    cuda_visible_devices: str | None
    uv_system_certs: str | None
    uv_python: str | None
    parity_require: str | None


@pytest.fixture
def uv_recorder(tmp_path: Path) -> tuple[Path, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log_path = tmp_path / "commands.jsonl"
    uv = bin_dir / "uv"
    uv.write_text(
        """#!/usr/bin/env python3
import json, os, sys
record = {
    'args': sys.argv[1:], 'cwd': os.getcwd(),
    'cuda_visible_devices': os.getenv('CUDA_VISIBLE_DEVICES'),
    'uv_system_certs': os.getenv('UV_SYSTEM_CERTS'),
    'uv_python': os.getenv('UV_PYTHON'),
    'parity_require': os.getenv('PARITY_REQUIRE'),
}
with open(os.environ['REPRO_LOG'], 'a') as stream:
    stream.write(json.dumps(record) + '\\n')
""",
        encoding="utf-8",
    )
    uv.chmod(0o755)
    return bin_dir, log_path


def _run_wrapper(
    tmp_path: Path,
    uv_recorder: tuple[Path, Path],
    script: str,
) -> subprocess.CompletedProcess[str]:
    bin_dir, log_path = uv_recorder
    env = os.environ | {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "REPRO_LOG": str(log_path),
    }
    return subprocess.run(
        ["bash", str(REPRODUCE_DIR / script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _calls(uv_recorder: tuple[Path, Path]) -> list[RecordedCall]:
    log_path = uv_recorder[1]
    return [json.loads(line) for line in log_path.read_text().splitlines()]


def _argv(*lines: str) -> list[str]:
    return shlex.split(" ".join(lines))


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        (
            "get-assets.sh",
            [
                _argv(
                    "run --package layout-fid",
                    "models/layout-fid/scripts/download_original.py",
                )
            ],
        ),
        (
            "generate-references.sh",
            [
                _argv(
                    "run --package layout-fid",
                    "models/layout-fid/scripts/generate_reference_outputs.py",
                    "--output .cache/layout-fid/references/tiny-layout-batch.pt",
                ),
            ],
        ),
        (
            "convert-checkpoints.sh",
            [
                _argv(
                    "run --package layout-fid --extra vendor",
                    "models/layout-fid/scripts/convert_original_checkpoint.py",
                    "--source layoutflow --dataset rico25",
                    "--checkpoint vendor/layout-flow/pretrained/fid_rico.pth.tar",
                    "--stats-val vendor/layout-flow/pretrained/FIDNet_musig_val_rico.pt",
                    "--stats-test vendor/layout-flow/pretrained/FIDNet_musig_test_rico.pt",
                    "--output-dir .cache/layout-fid/converted/layout-fid-rico25-layoutflow",
                ),
                _argv(
                    "run --package layout-fid --extra vendor",
                    "models/layout-fid/scripts/convert_original_checkpoint.py",
                    "--source layoutflow --dataset publaynet",
                    "--checkpoint vendor/layout-flow/pretrained/fid_publaynet.pth.tar",
                    "--stats-val vendor/layout-flow/pretrained/FIDNet_musig_val_publaynet.pt",
                    "--stats-test vendor/layout-flow/pretrained/FIDNet_musig_test_publaynet.pt",
                    "--output-dir .cache/layout-fid/converted/layout-fid-publaynet-layoutflow",
                ),
            ],
        ),
        (
            "smoke-test-loading.sh",
            [
                _argv(
                    "run --package layout-fid",
                    "models/layout-fid/scripts/smoke_from_pretrained.py",
                    "--model-id .cache/layout-fid/converted/layout-fid-rico25-layoutflow",
                ),
                _argv(
                    "run --package layout-fid",
                    "models/layout-fid/scripts/smoke_from_pretrained.py",
                    "--model-id .cache/layout-fid/converted/layout-fid-publaynet-layoutflow",
                ),
            ],
        ),
        (
            "run-parity-checks.sh",
            [
                _argv(
                    "run --package layout-fid pytest models/layout-fid/tests",
                    "-m 'not vendor_parity'",
                ),
                _argv(
                    "run --package layout-fid --extra vendor pytest",
                    "models/layout-fid/tests/vendor_parity -m vendor_parity -rs",
                ),
            ],
        ),
    ],
)
def test_wrappers_preserve_legacy_arguments_and_repository_root(
    script: str,
    expected: list[list[str]],
    tmp_path: Path,
    uv_recorder: tuple[Path, Path],
) -> None:
    result = _run_wrapper(tmp_path, uv_recorder, script)

    assert result.returncode == 0, result.stderr
    calls = _calls(uv_recorder)
    assert [call["args"] for call in calls] == expected
    assert all(call["cwd"] == str(ROOT) for call in calls)
    assert all(call["cuda_visible_devices"] == "" for call in calls)
    assert all(call["uv_system_certs"] == "1" for call in calls)
    assert all(call["uv_python"] == "3.11" for call in calls)
    assert [call["parity_require"] for call in calls] == (
        [None, "1"] if script == "run-parity-checks.sh" else [None] * len(calls)
    )
