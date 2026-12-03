"""CPU checks for the explicit Flex-DM evaluation parity harness."""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from vendor_parity.run_evaluation_parity import (
    _compare_metrics,
    _run_adapter,
    build_artifact,
    sha256_path,
)


def test_artifact_records_hashes_commits_predictions_and_metric_verdicts(
    tmp_path: Path,
) -> None:
    weights = tmp_path / "weights.bin"
    inputs = tmp_path / "inputs.json"
    weights.write_bytes(b"weights")
    inputs.write_bytes(b"inputs")
    package = {
        "predictions": [{"left": 1.0}],
        "prediction_count": 1,
        "out_of_bounds_count": 0,
        "prediction_frame": "original_input",
        "metrics": {"pos": {"left": 0.5}},
    }
    original = {**package, "metrics": {"pos": {"left": 0.5}}}

    artifact = build_artifact(
        weights,
        inputs,
        {"task_mode": "all_feat", "seed": 0},
        "package-commit",
        "original-commit",
        package,
        original,
    )

    assert artifact["sha256"] == {
        "weights": sha256_path(weights),
        "inputs": sha256_path(inputs),
        "package_predictions": sha256_path(
            tmp_path / artifact["prediction_files"]["package"]["path"]
        ),
        "original_predictions": sha256_path(
            tmp_path / artifact["prediction_files"]["original"]["path"]
        ),
    }
    assert artifact["source_commits"] == {
        "package": "package-commit",
        "original": "original-commit",
    }
    assert artifact["comparisons"]["metrics"]["pos.left"]["verdict"] == "pass"
    assert artifact["systems"]["package"]["prediction_count"] == 1


def test_metric_comparison_accepts_the_two_ulp_limit() -> None:
    higher = math.nextafter(math.nextafter(1.0, math.inf), math.inf)

    comparisons, passed = _compare_metrics(
        {"pos": {"left": 1.0}}, {"pos": {"left": higher}}
    )

    assert passed
    assert (
        comparisons["pos.left"]["absolute_difference"]
        <= comparisons["pos.left"]["two_ulp_bound"]
    )


def test_adapter_requires_all_shared_argument_tokens(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="all shared argument tokens"):
        _run_adapter(f"{sys.executable} -c pass", {}, tmp_path / "result.json")


def test_metric_mismatch_makes_harness_exit_nonzero(tmp_path: Path) -> None:
    weights = tmp_path / "weights.bin"
    inputs = tmp_path / "inputs.json"
    runner = tmp_path / "runner.py"
    weights.write_bytes(b"weights")
    inputs.write_bytes(b"inputs")
    runner.write_text(
        "import argparse, json\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--value', type=float)\n"
        "p.add_argument('--output')\n"
        "a = p.parse_known_args()[0]\n"
        "json.dump({'predictions': [], 'prediction_count': 0, "
        "'out_of_bounds_count': 0, 'prediction_frame': 'original_input', "
        "'metrics': {'pos': {'left': a.value}}}, open(a.output, 'w'))\n",
        encoding="utf-8",
    )
    script = Path(__file__).with_name("run_evaluation_parity.py")
    base = [
        sys.executable,
        str(script),
        "--weights",
        str(weights),
        "--inputs",
        str(inputs),
        "--settings",
        '{"task_mode":"all_feat","seed":0}',
        "--package-source-commit",
        "package-commit",
        "--original-source-commit",
        "original-commit",
    ]

    def adapter_command(value: str) -> str:
        return f"{sys.executable} {runner} --value {value} --output {{output}} --weights {{weights}} --inputs {{inputs}} --settings {{settings}}"

    package_command = adapter_command("0.5")
    original_command = adapter_command("0.75")

    result = subprocess.run(
        [
            *base,
            "--package-command",
            package_command,
            "--original-command",
            original_command,
            "--artifact",
            str(tmp_path / "artifact.json"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    artifact = json.loads((tmp_path / "artifact.json").read_text(encoding="utf-8"))
    assert artifact["comparisons"]["metrics"]["pos.left"]["verdict"] == "fail"
