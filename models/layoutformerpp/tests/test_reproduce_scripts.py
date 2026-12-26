from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
REPRODUCE = ROOT / "models" / "layoutformerpp" / "reproduce"
DATASETS = ("rico", "publaynet")
TASKS = ("gen_t", "gen_ts", "gen_r", "refinement", "completion", "ugen")


@pytest.fixture
def fake_uv(tmp_path: Path) -> tuple[dict[str, str], Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log_path = tmp_path / "uv.jsonl"
    uv_path = bin_dir / "uv"
    uv_path.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "with open(os.environ['UV_LOG'], 'a', encoding='utf-8') as log:\n"
        "    log.write(json.dumps([os.getcwd(), os.getenv('CUDA_VISIBLE_DEVICES'), "
        "os.getenv('LAYOUTFORMERPP_ORIGINAL_DIR'), sys.argv[1:]]) + '\\n')\n"
        "    log.flush()\n"
        "with open(os.environ['UV_LOG'], encoding='utf-8') as log:\n"
        "    call_count = sum(1 for _ in log)\n"
        "if os.getenv('UV_FAIL_AT') == str(call_count):\n"
        "    sys.exit(23)\n",
        encoding="utf-8",
    )
    uv_path.chmod(0o755)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.pop("LAYOUTFORMERPP_ORIGINAL_DIR", None)
    env.update(PATH=f"{bin_dir}{os.pathsep}{env['PATH']}", UV_LOG=str(log_path))
    return env, log_path


def read_calls(
    log_path: Path,
) -> list[tuple[str, str | None, str | None, list[str]]]:
    calls: list[tuple[str, str | None, str | None, list[str]]] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        cwd, cuda, original_dir, args = json.loads(line)
        calls.append((str(cwd), cuda, original_dir, [str(arg) for arg in args]))

    return calls


def test_reproduce_wrappers_preserve_commands_and_fail_fast(
    fake_uv: tuple[dict[str, str], Path], tmp_path: Path
) -> None:
    env, log_path = fake_uv
    scripts = (
        "get-assets.sh",
        "generate-references.sh",
        "convert-checkpoints.sh",
        "smoke-test-loading.sh",
        "run-parity-checks.sh",
    )

    for script in scripts:
        result = subprocess.run(
            ["bash", str(REPRODUCE / script), "unexpected"],
            cwd=tmp_path,
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 2

    assert not log_path.exists()

    cases = {
        "get-assets.sh": [
            "run",
            "--package",
            "layoutformerpp",
            "models/layoutformerpp/scripts/download_original.py",
            "--output-dir",
            ".cache/layoutformerpp/original",
            "--allow-pattern",
            "ckpts/**/final_checkpoint.pth.tar",
            "--allow-pattern",
            "ckpts/**/vocab.json",
        ],
        "smoke-test-loading.sh": [
            "run",
            "--package",
            "layoutformerpp",
            "models/layoutformerpp/scripts/smoke_from_pretrained.py",
            *[
                value
                for dataset in DATASETS
                for task in TASKS
                for value in (
                    "--path",
                    f".cache/layoutformerpp/converted/{dataset}_{task}",
                )
            ],
        ],
        "run-parity-checks.sh": [
            "run",
            "--package",
            "layoutformerpp",
            "--with",
            "pytest",
            "pytest",
            "models/layoutformerpp/tests/vendor_parity",
            "-m",
            "vendor_parity",
            "-q",
        ],
    }
    for script, args in cases.items():
        script_env = (
            env | {"CUDA_VISIBLE_DEVICES": "7"}
            if script == "run-parity-checks.sh"
            else env
        )
        result = subprocess.run(
            ["bash", str(REPRODUCE / script)],
            cwd=tmp_path,
            env=script_env,
            check=False,
        )
        assert result.returncode == 0
        cwd, cuda, original_dir, actual = read_calls(log_path)[-1]
        assert cwd == str(ROOT)
        expected_cuda = "7" if script == "run-parity-checks.sh" else ""
        assert cuda == expected_cuda
        assert original_dir == (
            ".cache/layoutformerpp/original"
            if script == "run-parity-checks.sh"
            else None
        )
        assert actual == args

    for script, runner, option, out_dir in (
        (
            "generate-references.sh",
            "export_reference.py",
            "--output-dir",
            "reference",
        ),
        (
            "convert-checkpoints.sh",
            "convert_checkpoint.py",
            "--checkpoint",
            "converted",
        ),
    ):
        log_path.write_text("", encoding="utf-8")
        result = subprocess.run(
            ["bash", str(REPRODUCE / script)], cwd=tmp_path, env=env, check=False
        )
        assert result.returncode == 0
        calls = read_calls(log_path)
        assert len(calls) == len(DATASETS) * len(TASKS)
        for (cwd, cuda, original_dir, actual), dataset, task in zip(
            calls,
            (dataset for dataset in DATASETS for _ in TASKS),
            (task for _ in DATASETS for task in TASKS),
        ):
            assert cwd == str(ROOT) and original_dir is None
            assert cuda == env.get("CUDA_VISIBLE_DEVICES")
            prefix = [
                "run",
                "--package",
                "layoutformerpp",
                f"models/layoutformerpp/scripts/{runner}",
            ]
            if runner == "export_reference.py":
                expected = prefix + [
                    "--dataset",
                    dataset,
                    "--task",
                    task,
                    "--seed",
                    "500",
                    option,
                    f".cache/layoutformerpp/{out_dir}/{dataset}_{task}",
                ]
            else:
                expected = prefix + [
                    option,
                    f".cache/layoutformerpp/original/ckpts/"
                    f"{dataset}_{task}/final_checkpoint.pth.tar",
                    "--dataset",
                    dataset,
                    "--task",
                    task,
                    "--output-dir",
                    f".cache/layoutformerpp/{out_dir}/{dataset}_{task}",
                ]
            assert actual == expected

    log_path.write_text("", encoding="utf-8")
    failing_env = env | {"UV_FAIL_AT": "3"}
    result = subprocess.run(
        ["bash", str(REPRODUCE / "generate-references.sh")],
        cwd=tmp_path,
        env=failing_env,
        check=False,
    )
    assert result.returncode == 23
    assert len(read_calls(log_path)) == 3
