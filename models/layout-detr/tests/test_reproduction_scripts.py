from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import cast


ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = ROOT / "models" / "layout-detr" / "reproduce"
PACKAGE_RUN = "run --package layout-detr"
REFERENCE_COMMAND = (
    "--extra vendor models/layout-detr/scripts/generate_reference_outputs.py "
    "--vendor-root vendor/layout-detr "
    "--checkpoint .cache/layout-detr/original/checkpoints/layoutdetr_ad_banner.pkl "
    "--background 'vendor/layout-detr/examples/Lumber 2 [header]EVERYTHING 10% OFF[body text]Friends & Family Savings Event[button]SHOP NOW[disclaimer]CODE FRIEND10.jpg' "
    "--texts 'EVERYTHING 10% OFF|Friends & Family Savings Event|SHOP NOW|CODE FRIEND10' "
    "--labels 'header|body text|button|disclaimer / footnote' --seed 0 "
    "--output-dir .cache/layout-detr/reference/lumber2"
)
STRICT_CONVERSION = (
    "--extra vendor models/layout-detr/scripts/convert_original_checkpoint.py "
    "--vendor-root vendor/layout-detr "
    "--checkpoint .cache/layout-detr/original/checkpoints/layoutdetr_ad_banner.pkl "
    "--output-dir .cache/layout-detr/converted/layout-detr-ad-banner-strict"
)
PARTIAL_CONVERSION = (
    "--extra convert models/layout-detr/scripts/convert_original_checkpoint.py "
    "--vendor-root vendor/layout-detr "
    "--checkpoint .cache/layout-detr/original/checkpoints/layoutdetr_ad_banner.pkl "
    "--output-dir .cache/layout-detr/converted/layout-detr-ad-banner --allow-partial"
)
STRICT_CONVERTED_DIR = ".cache/layout-detr/converted/layout-detr-ad-banner-strict"
ASSET_COMMAND = "--extra download models/layout-detr/scripts/download_original_assets.py --output-dir .cache/layout-detr/original"
ASSET_SCOPES = (
    ((), "--include model"),
    (("up-detr",), "--include model --include up-detr"),
    (("all",), "--include all"),
)
PARITY_COMMAND = "--extra vendor --with pytest --with pytest-cov pytest models/layout-detr/tests/vendor_parity -m vendor_parity --no-cov"
RecordedCommand = dict[str, str | list[str] | None]


def _recording_uv(tmp_path: Path) -> tuple[Path, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    record_path = tmp_path / "uv-record.json"
    fake_uv = bin_dir / "uv"
    fake_uv.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, pathlib, sys\n"
        "pathlib.Path(os.environ['UV_RECORD']).write_text(json.dumps({\n"
        "'argv': sys.argv[1:], 'cwd': os.getcwd(),\n"
        "'cuda': os.getenv('CUDA_VISIBLE_DEVICES'),\n"
        "'parity': os.getenv('PARITY_REQUIRE'),\n"
        "'vendor': os.getenv('LAYOUT_DETR_VENDOR_ROOT'),\n"
        "'checkpoint': os.getenv('LAYOUT_DETR_CHECKPOINT'),\n"
        "'reference': os.getenv('LAYOUT_DETR_REFERENCE_DIR'),\n"
        "'converted': os.getenv('LAYOUT_DETR_CONVERTED_DIR'),\n"
        "}) + '\\n')\n"
        "raise SystemExit(int(os.getenv('UV_EXIT', '0')))\n",
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)
    return bin_dir, record_path


def _run(
    tmp_path: Path,
    script_name: str,
    *arguments: str,
    cuda: str = "",
    uv_exit: int = 0,
) -> tuple[subprocess.CompletedProcess[str], RecordedCommand | None]:
    bin_dir, record_path = _recording_uv(tmp_path)
    environment = os.environ | {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "UV_RECORD": str(record_path),
        "CUDA_VISIBLE_DEVICES": cuda,
        "UV_EXIT": str(uv_exit),
    }
    result = subprocess.run(
        ["bash", str(SCRIPT_DIR / script_name), *arguments],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    record = (
        cast(RecordedCommand, json.loads(record_path.read_text(encoding="utf-8")))
        if record_path.exists()
        else None
    )
    return result, record


def test_reproduction_scripts_preserve_legacy_commands(tmp_path: Path) -> None:
    cases = [
        *[
            ("get-assets.sh", arguments, "", f"{ASSET_COMMAND} {include_args}")
            for arguments, include_args in ASSET_SCOPES
        ],
        ("generate-references.sh", ("0",), "7", REFERENCE_COMMAND),
        ("convert-checkpoints.sh", ("0",), "7", STRICT_CONVERSION),
        ("convert-checkpoints.sh", ("--partial",), "", PARTIAL_CONVERSION),
        (
            "smoke-test-loading.sh",
            (),
            "",
            "models/layout-detr/scripts/smoke_from_pretrained.py --model-dir .cache/layout-detr/converted/layout-detr-ad-banner-strict",
        ),
        ("run-parity-checks.sh", ("1",), "7", PARITY_COMMAND),
    ]
    for script, arguments, cuda, command in cases:
        result, record = _run(tmp_path, script, *arguments, cuda=cuda)

        assert result.returncode == 0
        assert record is not None
        assert record["argv"] == shlex.split(f"{PACKAGE_RUN} {command}")
        assert record["cwd"] == str(ROOT)
        expected_cuda = cuda
        if (
            arguments
            and arguments[0] != "--partial"
            and script.endswith(
                ("-references.sh", "-checkpoints.sh", "-parity-checks.sh")
            )
        ):
            expected_cuda = arguments[0]
        assert record["cuda"] == expected_cuda
        if script == "run-parity-checks.sh":
            assert record["parity"] == "1"
            assert record["vendor"] == "vendor/layout-detr"
            assert (
                record["checkpoint"]
                == ".cache/layout-detr/original/checkpoints/layoutdetr_ad_banner.pkl"
            )
            assert record["reference"] == ".cache/layout-detr/reference/lumber2"
            assert record["converted"] == STRICT_CONVERTED_DIR
        else:
            assert record["parity"] is None


def test_gpu_wrappers_require_one_device(tmp_path: Path) -> None:
    for script in (
        "convert-checkpoints.sh",
        "generate-references.sh",
        "run-parity-checks.sh",
    ):
        for arguments in ((), ("",), ("0,1",), ("0 1",), ("0", "--unknown")):
            result, record = _run(tmp_path, script, *arguments, cuda="7")

            assert result.returncode == 2
            assert "GPU_ID" in result.stderr or "Unexpected arguments" in result.stderr
            assert record is None

    result, record = _run(tmp_path, "convert-checkpoints.sh", "--partial", "0", cuda="")
    assert result.returncode == 2
    assert "Unexpected arguments" in result.stderr
    assert record is None


def test_reference_wrapper_stops_when_uv_fails(tmp_path: Path) -> None:
    result, record = _run(tmp_path, "generate-references.sh", "0", uv_exit=23)

    assert result.returncode == 23
    assert record is not None


def test_help_exits_before_uv_for_every_reproduction_script(tmp_path: Path) -> None:
    bin_dir, record_path = _recording_uv(tmp_path)
    environment = os.environ | {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "UV_RECORD": str(record_path),
        "CUDA_VISIBLE_DEVICES": "",
    }
    for script in sorted(SCRIPT_DIR.glob("*.sh")):
        result = subprocess.run(
            ["bash", str(script), "--help"],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

        assert result.returncode == 0
        assert result.stdout.startswith(
            f"usage: bash models/layout-detr/reproduce/{script.name}"
        )
        assert not record_path.exists()
