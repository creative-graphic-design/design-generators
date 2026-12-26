from __future__ import annotations

import os
from pathlib import Path
import shlex
import subprocess
import uuid

import pytest

ROOT = Path(__file__).resolve().parents[3]
REPRODUCE = ROOT / "models" / "ralf" / "reproduce"
SCRIPTS = "get-assets.sh generate-references.sh convert-checkpoints.sh smoke-test-loading.sh run-parity-checks.sh".split()
FakeCommands = tuple[Path, Path, dict[str, str]]


@pytest.fixture
def fake_commands() -> FakeCommands:
    root = ROOT / ".cache" / "ralf" / "reproduction-tests" / uuid.uuid4().hex
    bindir = root / "bin"
    bindir.mkdir(parents=True)
    log = root / "calls.txt"
    log.touch()
    stub = '#!/usr/bin/env bash\nset -euo pipefail\nprintf \'%q \' "$CUDA_VISIBLE_DEVICES" "$@" >> "$CALL_LOG"\nprintf \'\\n\' >> "$CALL_LOG"\n'
    evaluator = bindir / "evaluator-python"
    for command in (bindir / "uv", evaluator):
        command.write_text(stub, encoding="utf-8")
        command.chmod(0o755)
    env = os.environ | {
        "CALL_LOG": str(log),
        "PATH": os.pathsep.join((str(bindir), os.environ["PATH"])),
        "CUDA_VISIBLE_DEVICES": "caller-device",
    }
    return root, evaluator, env


def _run(
    script: str, args: list[str], root: Path, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(REPRODUCE / script), *args],
        cwd=root,
        env=env,
        capture_output=True,
        check=False,
        text=True,
    )


def _calls(root: Path) -> list[list[str]]:
    return [
        shlex.split(line)
        for line in (root / "calls.txt").read_text(encoding="utf-8").splitlines()
    ]


def test_help_and_gpu_argument_validation(fake_commands: FakeCommands) -> None:
    root, _, env = fake_commands
    for script in SCRIPTS:
        result = _run(script, ["--help"], root, env)
        assert result.returncode == 0 and result.stdout.startswith("Usage:")
    for args in ([], [""], ["0,1"], ["0", "extra"]):
        assert _run("generate-references.sh", args, root, env).returncode == 2
    valid = "3 data python pku unconditional campaign output freeze".split()
    invalid_parity_args = [
        list(map(str, args))
        for args in (
            valid[1:],
            ["", *valid[1:]],
            ["0,1", *valid[1:]],
            [*valid, "extra"],
        )
    ]
    for args in invalid_parity_args:
        assert _run("run-parity-checks.sh", args, root, env).returncode == 2
    assert _calls(root) == []


def test_asset_and_reference_commands(fake_commands: FakeCommands) -> None:
    root, _, env = fake_commands
    assert _run("get-assets.sh", [], root, env).returncode == 0
    assert _run("generate-references.sh", ["2"], root, env).returncode == 0
    calls = _calls(root)
    assert calls[0] == [
        "caller-device",
        *"run --package ralf --extra download models/ralf/scripts/download_original_assets.py --cache-dir .cache/ralf/cache --zip-path .cache/ralf/cache.zip --manifest .cache/ralf/cache_manifest.json --download --unzip".split(),
    ]
    assert calls[1] == [
        "2",
        *"run --package ralf --extra vendor models/ralf/scripts/generate_reference_outputs.py --job-dir .cache/ralf/cache/training_logs/ralf_uncond_cgl --cache-dir .cache/ralf/cache --output-dir .cache/ralf/references --seed 0 --split test --gpu 2 --condition-type uncond --batch-size 1 --run-vendor".split(),
    ]


def test_conversion_and_smoke_commands(fake_commands: FakeCommands) -> None:
    root, _, env = fake_commands
    assert _run("convert-checkpoints.sh", [], root, env).returncode == 0
    calls = _calls(root)
    assert len(calls) == 12
    assert all(
        call[1:7]
        == "run --package ralf --extra vendor models/ralf/scripts/convert_original_checkpoint.py".split()
        for call in calls
    )
    outputs = [call[call.index("--output-dir") + 1] for call in calls]
    tasks = "unconditional label label-size completion refinement relation".split()
    assert outputs == [
        f".cache/ralf/converted/ralf-{dataset}-{task}-strict"
        for dataset in ("cgl", "pku")
        for task in tasks
    ]
    (root / "calls.txt").write_text("", encoding="utf-8")
    assert _run("smoke-test-loading.sh", [], root, env).returncode == 0
    smoke = " ".join(_calls(root)[0][1:])
    assert smoke.startswith("run --package ralf python -c ")
    assert (
        'RalfPipeline.from_pretrained(".cache/ralf/converted/ralf-cgl-unconditional-strict")'
        in smoke
    )
    assert 'condition_type="unconditional", seed=0, top_k=5' in smoke


def test_parity_seed_vendor_and_path_arguments(fake_commands: FakeCommands) -> None:
    root, evaluator, env = fake_commands
    data, campaign, vendor = (
        root / name for name in ("data input", "campaign root", "vendor job")
    )
    for directory in (data, campaign, vendor):
        directory.mkdir()
    freeze, output = root / "runtime-freeze.txt", root / "out"
    freeze.write_text("torch==2.8.0+cu128\n", encoding="utf-8")
    common = [
        "3",
        str(data),
        str(evaluator),
        "cgl",
        "relation",
        str(campaign),
        str(output),
        str(freeze),
    ]
    result = _run("run-parity-checks.sh", common, root, env)
    assert result.returncode == 0, result.stderr
    calls = _calls(root)
    assert calls[0] == [
        "3",
        *"run --package ralf --extra vendor --with pytest pytest models/ralf/tests/vendor_parity -m vendor_parity -q".split(),
    ]
    rows = calls[1:]
    assert len(rows) == 3 and all(row[0] == "3" for row in rows)
    assert [row[row.index("--seed") + 1] for row in rows] == ["0", "1", "2"]
    for seed, row in enumerate(rows):
        assert row[row.index("--output-root") + 1] == str(
            output / "cgl" / "relation" / f"seed-{seed}"
        )
    assert all(
        row[row.index("--dataset-root") + 1] == str(data)
        and row[row.index("--campaign-root") + 1] == str(campaign)
        and "--disable-cudnn" not in row
        and "" not in row
        for row in rows
    )
    (root / "calls.txt").write_text("", encoding="utf-8")
    args = [
        *common[:3],
        "cgl",
        "unconditional",
        str(campaign),
        str(output),
        str(freeze),
        str(vendor),
    ]
    result = _run("run-parity-checks.sh", args, root, env)
    assert result.returncode == 0, result.stderr
    row = _calls(root)[1][1:]
    assert (
        row[row.index("--vendor-job-path") + 1] == str(vendor)
        and "--disable-cudnn" in row
    )
