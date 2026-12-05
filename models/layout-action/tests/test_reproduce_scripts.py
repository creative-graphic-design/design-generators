from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
REPRODUCE_DIR = REPOSITORY_ROOT / "models" / "layout-action" / "reproduce"
FAKE_UV_DIR = Path(__file__).parent / "fixtures" / "reproduce"


def test_reproduction_scripts_forward_fixed_commands_to_uv(tmp_path: Path) -> None:
    record = tmp_path / "uv-calls.jsonl"
    environment = os.environ.copy()
    environment.update(
        {
            "PATH": f"{FAKE_UV_DIR}{os.pathsep}{environment['PATH']}",
            "UV_RECORD": str(record),
            "GPU_ID": "7",
            "CUDA_VISIBLE_DEVICES": "",
        }
    )
    environment["ASSET_SOURCE_DIR"] = str(tmp_path / "ignored assets")

    for script_name in (
        "get-assets.sh",
        "generate-references.sh",
        "convert-checkpoints.sh",
        "smoke-test-loading.sh",
        "run-parity-checks.sh",
    ):
        subprocess.run(
            ["bash", str(REPRODUCE_DIR / script_name)],
            cwd=tmp_path,
            env=environment,
            check=True,
        )

    source_root = tmp_path / "original assets"
    source_root.mkdir()
    subprocess.run(
        [
            "bash",
            str(REPRODUCE_DIR / "get-assets.sh"),
            "--source-dir",
            str(source_root),
        ],
        cwd=tmp_path,
        env=environment,
        check=True,
    )

    calls = [json.loads(line) for line in record.read_text().splitlines()]
    assert len(calls) == 8
    assert all(call["cwd"] == str(REPOSITORY_ROOT) for call in calls)
    assert calls[0]["argv"][-3:] == [
        "--output-dir",
        ".cache/layout-action/original",
        "--download",
    ]
    assert calls[7]["argv"][-2:] == [
        "--source-dir",
        str(source_root),
    ]

    reference_calls = [
        call
        for call in calls
        if any("generate_reference_outputs.py" in arg for arg in call["argv"])
    ]
    reference_datasets = [
        call["argv"][call["argv"].index("--dataset") + 1] for call in reference_calls
    ]
    assert reference_datasets == ["rico", "publaynet"]
    assert all(call["cuda_visible_devices"] == "7" for call in reference_calls)

    conversion_calls = [
        call
        for call in calls
        if any("convert_original_checkpoint.py" in arg for arg in call["argv"])
    ]
    conversion_datasets = [
        call["argv"][call["argv"].index("--dataset") + 1] for call in conversion_calls
    ]
    assert conversion_datasets == ["rico", "publaynet"]
    smoke_calls = [
        call
        for call in calls
        if any("smoke_from_pretrained.py" in arg for arg in call["argv"])
    ]
    assert [call["argv"] for call in smoke_calls] == [
        [
            "run",
            "--package",
            "layout-action",
            "models/layout-action/scripts/smoke_from_pretrained.py",
            ".cache/layout-action/converted/layout-action-rico13",
        ],
    ]
    parity_call = next(call for call in calls if "vendor_parity" in call["argv"])
    assert parity_call["argv"][-3:] == [
        "models/layout-action/tests",
        "-m",
        "vendor_parity",
    ]
    assert parity_call["cuda_visible_devices"] == "7"
    assert parity_call["vendor_root"] == "vendor/layout-action/LayoutAction"
    assert parity_call["asset_dir"] == ".cache/layout-action/original"
    assert parity_call["reference_dir"] == ".cache/layout-action/references"


def test_reference_script_stops_when_a_dataset_command_fails(tmp_path: Path) -> None:
    record = tmp_path / "uv-calls.jsonl"
    environment = os.environ.copy()
    environment.update(
        {
            "PATH": f"{FAKE_UV_DIR}{os.pathsep}{environment['PATH']}",
            "UV_RECORD": str(record),
            "UV_FAIL_ON": "publaynet",
            "GPU_ID": "7",
            "CUDA_VISIBLE_DEVICES": "",
        }
    )

    result = subprocess.run(
        ["bash", str(REPRODUCE_DIR / "generate-references.sh")],
        cwd=tmp_path,
        env=environment,
        check=False,
    )

    assert result.returncode == 23
    calls = [json.loads(line) for line in record.read_text().splitlines()]
    datasets = [call["argv"][call["argv"].index("--dataset") + 1] for call in calls]
    assert datasets == ["rico", "publaynet"]


def test_reproduction_script_help_exits_before_uv_or_gpu_validation(
    tmp_path: Path,
) -> None:
    environment = os.environ.copy()
    environment["PATH"] = f"{FAKE_UV_DIR}{os.pathsep}{os.environ['PATH']}"
    environment["CUDA_VISIBLE_DEVICES"] = ""
    environment.pop("GPU_ID", None)
    environment.pop("UV_RECORD", None)

    for script in REPRODUCE_DIR.glob("*.sh"):
        result = subprocess.run(
            ["bash", str(script), "--help"],
            cwd=tmp_path,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "usage:" in result.stdout
