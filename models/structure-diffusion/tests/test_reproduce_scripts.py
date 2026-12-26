from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
REPRODUCE = ROOT / "models" / "structure-diffusion" / "reproduce"
SCRIPTS = (
    "get-assets.sh",
    "smoke-test-loading.sh",
    "run-parity-checks.sh",
)


def _fake_commands(tmp_path: Path) -> tuple[dict[str, str], Path]:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir(parents=True)
    calls = tmp_path / "calls.jsonl"
    body = (
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "resolution = os.environ.get('SDG_COMPARE_RESOLUTION')\n"
        "if resolution == '64':\n"
        "    report_dir = os.environ['STRUCTURE_DIFFUSION_PARITY_OUTPUT']\n"
        "    os.makedirs(report_dir, exist_ok=True)\n"
        "    with open(os.path.join(report_dir, 'cpu-64.json'), 'w', encoding='utf-8') as report:\n"
        "        json.dump({'elapsed_seconds': json.loads(os.environ['FAKE_ELAPSED_SECONDS'])}, report)\n"
        "with open(os.environ['CALL_LOG'], 'a', encoding='utf-8') as stream:\n"
        "    stream.write(json.dumps({'name': os.path.basename(sys.argv[0]), "
        "'args': sys.argv[1:], 'cwd': os.getcwd(), "
        "'environment': {key: os.environ.get(key) for key in "
        "('UV_NO_SYNC', 'PYTHONPATH', 'PARITY_REQUIRE', "
        "'SDG_COMPARE_RESOLUTION')}}) + '\\n')\n"
    )
    for name in ("git", "uv"):
        command = fake_bin / name
        command.write_text(body, encoding="utf-8")
        command.chmod(0o755)

    environment = os.environ | {
        "CALL_LOG": str(calls),
        "FAKE_ELAPSED_SECONDS": "126.777",
        "STRUCTURE_DIFFUSION_PARITY_OUTPUT": str(tmp_path / "parity"),
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
    }
    return environment, calls


def _run(
    tmp_path: Path,
    environment: dict[str, str],
    script_name: str,
    *arguments: str,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(REPRODUCE / script_name), *arguments],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("script_name", SCRIPTS)
def test_help_does_not_run_external_commands(tmp_path: Path, script_name: str) -> None:
    environment, calls = _fake_commands(tmp_path)

    result = _run(tmp_path, environment, script_name, "--help")

    assert result.returncode == 0
    assert "usage:" in result.stdout
    assert not calls.exists()


@pytest.mark.parametrize("script_name", SCRIPTS)
@pytest.mark.parametrize("arguments", [("extra",), ("",), ("1,2",)])
def test_scripts_reject_positional_arguments(
    tmp_path: Path, script_name: str, arguments: tuple[str, ...]
) -> None:
    environment, calls = _fake_commands(tmp_path)

    result = _run(tmp_path, environment, script_name, *arguments)

    assert result.returncode == 2
    assert result.stderr == "This command takes no arguments.\n"
    assert not calls.exists()


def test_asset_wrapper_initializes_only_the_pinned_reference_source(
    tmp_path: Path,
) -> None:
    environment, calls_path = _fake_commands(tmp_path)

    result = _run(tmp_path, environment, "get-assets.sh")

    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in calls_path.read_text().splitlines()]
    assert [(call["name"], call["args"]) for call in calls] == [
        (
            "git",
            ["submodule", "update", "--init", "vendor/structured-diffusion-guidance"],
        ),
    ]
    assert all(call["cwd"] == str(ROOT) for call in calls)


def test_smoke_wrapper_runs_only_the_tiny_local_round_trip(
    tmp_path: Path,
) -> None:
    environment, calls_path = _fake_commands(tmp_path)

    result = _run(tmp_path, environment, "smoke-test-loading.sh")

    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in calls_path.read_text().splitlines()]
    assert len(calls) == 1
    assert calls[0]["name"] == "uv"
    assert calls[0]["args"] == [
        "run",
        "--package",
        "structure-diffusion",
        "--with",
        "pytest",
        "pytest",
        "models/structure-diffusion/tests/test_pipeline_structure_diffusion.py::test_pipeline_save_pretrained_from_pretrained_round_trip",
        "-q",
    ]
    assert calls[0]["environment"]["UV_NO_SYNC"] == "1"


@pytest.mark.parametrize(
    ("elapsed_seconds", "expected_resolutions", "expected_returncode"),
    [
        ("126.777", ["64", "512"], 0),
        ("4000", ["64"], 1),
        ("true", ["64"], 2),
    ],
)
def test_parity_wrapper_gates_512_from_fake_rehearsal_report(
    tmp_path: Path,
    elapsed_seconds: str,
    expected_resolutions: list[str],
    expected_returncode: int,
) -> None:
    environment, calls_path = _fake_commands(tmp_path)
    environment["FAKE_ELAPSED_SECONDS"] = elapsed_seconds

    result = _run(tmp_path, environment, "run-parity-checks.sh")

    assert result.returncode == expected_returncode, result.stderr
    calls = [json.loads(line) for line in calls_path.read_text().splitlines()]
    assert [call["environment"]["SDG_COMPARE_RESOLUTION"] for call in calls] == (
        expected_resolutions
    )
    assert calls[0]["args"][-1] == "-s"
    if elapsed_seconds == "true":
        assert "Cannot read a valid elapsed_seconds" in result.stderr
        return

    if expected_returncode:
        assert "Stopping before 512x512" in result.stderr
        assert "exceeds the 0.5 CU cap" in result.stderr
        return

    assert result.stderr == ""
    assert len(calls) == 2
    expected_arguments = [
        "run",
        "--package",
        "structure-diffusion",
        "--with",
        "pytest",
        "pytest",
        "models/structure-diffusion/tests/vendor_parity/test_cpu_image_parity.py",
        "-m",
        "vendor_parity",
        "-vv",
        "-s",
    ]
    assert all(call["name"] == "uv" for call in calls)
    assert all(call["args"] == expected_arguments for call in calls)
    assert json.loads(
        (
            Path(environment["STRUCTURE_DIFFUSION_PARITY_OUTPUT"]) / "cpu-64.json"
        ).read_text()
    ) == {"elapsed_seconds": float(elapsed_seconds)}
    assert all(call["environment"]["UV_NO_SYNC"] == "1" for call in calls)
    assert all(
        call["environment"]["PYTHONPATH"] == "vendor/structured-diffusion-guidance"
        and call["environment"]["PARITY_REQUIRE"] == "1"
        for call in calls
    )
