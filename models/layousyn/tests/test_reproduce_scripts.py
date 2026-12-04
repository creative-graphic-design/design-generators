from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]


def _write_fake_command(path: Path) -> None:
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "with open(os.environ['CALL_LOG'], 'a', encoding='utf-8') as stream:\n"
        "    stream.write(json.dumps({'name': os.path.basename(sys.argv[0]), "
        "'args': sys.argv[1:], 'cwd': os.getcwd()}) + '\\n')\n"
        "if os.path.basename(sys.argv[0]) == 'uv' and "
        "any(arg.endswith('download_original.py') for arg in sys.argv):\n"
        "    print(os.environ['SNAPSHOT_FIXTURE'])\n",
        encoding="utf-8",
    )
    path.chmod(0o755)


def test_asset_and_conversion_steps_share_the_downloaded_snapshot(
    tmp_path: Path,
) -> None:
    package_root = tmp_path / "models" / "layousyn"
    reproduce_dir = package_root / "reproduce"
    shutil.copytree(REPO_ROOT / "models" / "layousyn" / "reproduce", reproduce_dir)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    for command in ("git", "uv"):
        _write_fake_command(fake_bin / command)

    call_log = tmp_path / "calls.jsonl"
    snapshot = tmp_path / "snapshot-cache" / "lay-your-scene"
    env = os.environ.copy()
    env.update(
        {
            "CALL_LOG": str(call_log),
            "CUDA_VISIBLE_DEVICES": "",
            "PATH": f"{fake_bin}{os.pathsep}{env['PATH']}",
            "SNAPSHOT_FIXTURE": str(snapshot),
        }
    )

    assets_result = subprocess.run(
        ["bash", str(reproduce_dir / "get-assets.sh")],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert assets_result.returncode == 0, assets_result.stderr

    snapshot_path = tmp_path / ".cache" / "layousyn" / "snapshot_path"
    assert snapshot_path.read_text(encoding="utf-8") == f"{snapshot}\n"

    conversion_result = subprocess.run(
        ["bash", str(reproduce_dir / "convert-checkpoints.sh")],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert conversion_result.returncode == 0, conversion_result.stderr

    calls = [json.loads(line) for line in call_log.read_text().splitlines()]

    assert calls[0]["name"] == "git"
    assert calls[0]["args"] == [
        "submodule",
        "update",
        "--init",
        "vendor/lay-your-scene",
    ]
    assert calls[1]["args"] == [
        "run",
        "--locked",
        "--package",
        "layousyn",
        "models/layousyn/scripts/download_original.py",
    ]
    assert calls[2]["args"] == [
        "run",
        "--locked",
        "--package",
        "layousyn",
        "models/layousyn/scripts/convert_checkpoint.py",
        "--checkpoint-path",
        f"{snapshot}/grit/model.pt",
        "--config-path",
        f"{snapshot}/grit/config.json",
        "--output-dir",
        ".cache/layousyn/converted",
        "--variant-name",
        "grit",
    ]
    assert all(call["cwd"] == str(tmp_path) for call in calls)
