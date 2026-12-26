from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from contextlib import redirect_stderr
import unittest
from typing import TypedDict, cast
from unittest.mock import patch

import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_full_runs as scorer


def test_metric_count_and_shared_settings_validation() -> None:
    assert sum(len(metrics) for metrics in scorer.TASK_METRICS.values()) == 19
    scorer.validate_shared_settings([("original", {}), ("package", {})])
    with pytest.raises(scorer.ScoringError, match="settings differ"):
        scorer.validate_shared_settings(
            [("original", {}), ("package", {"batch_size": 128})]
        )


def test_read_json_requires_an_object(tmp_path: Path) -> None:
    path = tmp_path / "record.json"
    path.write_text("[]")
    with pytest.raises(scorer.ScoringError, match="expected a JSON object"):
        scorer.read_json(path)


def test_criterion_rejects_unregistered_content(tmp_path: Path) -> None:
    path = tmp_path / "criterion.md"
    path.write_text("not the registered criterion")
    with pytest.raises(scorer.ScoringError, match="criterion SHA-256 mismatch"):
        scorer.check_criterion(path)


class MetricResult(TypedDict):
    original_range: list[float]
    package_range: list[float]
    ranges_intersect_inclusively: bool
    original_seed_values: list[float]


class CompletionResult(TypedDict):
    global_step: int
    measured_updates: int


class DatasetResult(TypedDict):
    classification: str
    metric_count: int
    metrics_passing: int
    metrics: dict[str, MetricResult]
    completion_proof: dict[str, dict[str, CompletionResult]]


class ScoreResult(TypedDict):
    datasets: dict[str, DatasetResult]


class ScorerTests(unittest.TestCase):
    def test_cli_requires_all_path_arguments(self) -> None:
        with (
            patch.object(sys, "argv", ["score_full_runs.py"]),
            redirect_stderr(io.StringIO()) as stderr,
        ):
            with self.assertRaises(SystemExit) as raised:
                scorer.main()
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("--root, --criterion, --logs-root", stderr.getvalue())

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.root = self.base / "full-runs"
        self.logs = self.base / "logs"
        self.logs.mkdir()
        self.criterion = self.base / "criterion.md"
        self.criterion.write_text("synthetic criterion\n")
        self.dataset = "publaynet"
        self.expected_updates = scorer.EXPECTED_UPDATES[self.dataset]
        self.batch_count = scorer.EXPECTED_BATCHES_PER_EPOCH[self.dataset]

    def write_fixture(
        self,
        *,
        package_values: list[float] | None = None,
        seed_count: int = 3,
    ) -> None:
        package_values = package_values or [0.5, 1.5, 2.5, 3.5]
        for system in ("original", "package"):
            for seed in range(seed_count):
                run_dir = self.root / self.dataset / system / f"seed{seed}"
                run_dir.mkdir(parents=True)
                raw = f"weights-{system}-{seed}".encode()
                (run_dir / "raw-final.pt").write_bytes(raw)
                raw_sha = hashlib.sha256(raw).hexdigest()
                manifest = {
                    "source_commit": scorer.EXPECTED_SOURCE_COMMIT,
                    "dataset": self.dataset,
                    "system": system,
                    "training_seed": seed,
                    "loader_seed": 42975 + seed,
                    "config": f"models/lace/configs/training/lace_{self.dataset}.yaml",
                    "rehearsal_only": False,
                    "artifacts": {"raw_final_weights_sha256": raw_sha},
                }
                (run_dir / "launch-manifest.json").write_text(json.dumps(manifest))
                training = {
                    "dataset": self.dataset,
                    "system": system,
                    "training_seed": seed,
                    "loader_seed": 42975 + seed,
                    "epochs": 50,
                    "max_updates": None,
                    "raw_final_weights_sha256": raw_sha,
                }
                (run_dir / "training.json").write_text(json.dumps(training))
                task_values = {}
                for task, metrics in scorer.TASK_METRICS.items():
                    values = []
                    for index, _ in enumerate(metrics):
                        if task == "uncond" and index == 0:
                            value = (
                                seed if system == "original" else package_values[seed]
                            )
                        else:
                            value = float(index + seed) + (
                                0.5 if system == "package" else 0.0
                            )
                        values.append(value)
                    task_values[task] = values
                evaluation = {
                    "dataset": self.dataset,
                    "test_layouts": scorer.EXPECTED_TEST_LAYOUTS[self.dataset],
                    "weights": str(run_dir / "raw-final.pt"),
                    "weights_sha256": raw_sha,
                    "settings": {
                        **scorer.EXPECTED_SETTINGS,
                        **scorer.EXPECTED_FID[self.dataset],
                    },
                    "tasks": task_values,
                }
                (run_dir / "evaluation.json").write_text(json.dumps(evaluation))
                if system == "package":
                    checkpoint = (
                        run_dir
                        / "lightning_logs"
                        / "version_0"
                        / "checkpoints"
                        / "epoch=49-step=61700.ckpt"
                    )
                    checkpoint.parent.mkdir(parents=True)
                    torch.save(
                        {"global_step": self.expected_updates, "epoch": 49}, checkpoint
                    )
                else:
                    log = (
                        self.logs / f"{self.dataset}-original-seed{seed}-job{seed}.out"
                    )
                    log.write_bytes(
                        f"train diffusion epoch 49: 100%|########| {self.batch_count}/{self.batch_count} [done]\r".encode()
                    )

    def score(self) -> ScoreResult:
        with patch.object(scorer, "check_criterion"):
            return cast(
                ScoreResult,
                scorer.score_root(
                    self.root, self.criterion, self.logs, datasets=[self.dataset]
                ),
            )

    def test_pass_and_nineteen_metrics(self) -> None:
        self.write_fixture()
        result = self.score()["datasets"][self.dataset]
        self.assertEqual(result["classification"], "pass")
        self.assertEqual(result["metric_count"], 19)
        self.assertEqual(result["metrics_passing"], 19)
        self.assertEqual(
            result["completion_proof"]["original"]["0"]["measured_updates"], 61700
        )
        self.assertEqual(
            result["completion_proof"]["package"]["0"]["global_step"], 61700
        )

    def test_miss_requests_only_the_registered_seed3_extension(self) -> None:
        self.write_fixture(package_values=[10.0, 11.0, 12.0])
        result = self.score()["datasets"][self.dataset]
        self.assertEqual(result["classification"], "seed3_required")
        self.assertFalse(
            result["metrics"]["uncond.alignment"]["ranges_intersect_inclusively"]
        )

    def test_seed3_pair_recomputes_after_an_initial_miss(self) -> None:
        self.write_fixture(package_values=[10.0, 11.0, 12.0, 3.0], seed_count=4)
        result = self.score()["datasets"][self.dataset]
        self.assertEqual(result["classification"], "pass")
        self.assertEqual(
            len(result["metrics"]["uncond.alignment"]["original_seed_values"]), 4
        )
