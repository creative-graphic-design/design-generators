#!/usr/bin/env python3
"""Score LACE full-run evaluation envelopes without GPU use."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import TypeAlias, TypedDict, cast

JsonObject: TypeAlias = dict[str, object]
MetricValues: TypeAlias = dict[str, list[int | float]]


class Manifest(TypedDict, total=False):
    source_commit: str
    dataset: str
    system: str
    training_seed: int
    seed: int
    loader_seed: int
    config: str
    rehearsal_only: bool
    artifacts: JsonObject


class TrainingRecord(TypedDict, total=False):
    dataset: str
    system: str
    training_seed: int
    loader_seed: int
    epochs: int
    max_updates: int | None
    raw_final_weights_sha256: str


class EvaluationSettings(TypedDict, total=False):
    evaluator: str
    batch_size: int
    ddim_steps: int
    beautify: bool
    sampling_seed_per_batch: str
    feature_cache_sha256: str
    fidnet_sha256: str


class Evaluation(TypedDict, total=False):
    dataset: str
    test_layouts: int
    weights_sha256: str
    settings: EvaluationSettings
    tasks: MetricValues


EXPECTED_CRITERION_SHA256 = (
    "cf8da142ce0c4fe8d1436d2a6d0a95d061e720ae274a64bd52ce6acf22f16a22"
)
EXPECTED_SOURCE_COMMIT = "23752e1df1cabb576acc81b43fe69e2ac950d587"
EXPECTED_TEST_LAYOUTS = {"publaynet": 11142, "rico25": 4218}
EXPECTED_UPDATES = {"publaynet": 61700, "rico25": 70050}
EXPECTED_BATCHES_PER_EPOCH = {"publaynet": 1234, "rico25": 1401}
EXPECTED_SETTINGS = {
    "evaluator": "vendor/lace/test.py:test_all",
    "batch_size": 256,
    "ddim_steps": 100,
    "beautify": False,
    "sampling_seed_per_batch": "20260000 + batch_index",
}
EXPECTED_FID = {
    "publaynet": {
        "feature_cache_sha256": "211cab2e21ffc64e39a67972fa76a7aaa2ae6331b1d3e914abbe0cb39d542642",
        "fidnet_sha256": "ff7208304e5c5f673ddd7cd5d73f85a0982df97a70713016f1b034a9c972d6fd",
    },
    "rico25": {
        "feature_cache_sha256": "7484c83bc7a625f3e2c7fddf84ebec0c1ff8d83bce2a6e9374b972fb121de0bd",
        "fidnet_sha256": "3e99f113bdea8f6e4623103bea88aff6217f322eef3deba5a787f3acd19e3296",
    },
}
TASK_METRICS = {
    "uncond": ("alignment", "fid", "overlap"),
    "c": ("alignment", "fid", "maximum_iou", "overlap"),
    "cwh": ("alignment", "fid", "maximum_iou", "overlap"),
    "complete": ("alignment", "fid", "maximum_iou", "overlap"),
    "refine": ("alignment", "fid", "maximum_iou", "overlap"),
}
PROGRESS_RE = re.compile(rb"train diffusion epoch\s+(\d+):[^\n]{0,1600}?(\d+)/(\d+)")


class ScoringError(ValueError):
    """An input does not satisfy the frozen evaluation criterion."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> JsonObject:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ScoringError(f"cannot read JSON record {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ScoringError(f"expected a JSON object in {path}")
    return cast(JsonObject, value)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ScoringError(message)


def check_criterion(path: Path) -> str:
    actual = sha256(path)
    require(
        actual == EXPECTED_CRITERION_SHA256,
        f"criterion SHA-256 mismatch: expected {EXPECTED_CRITERION_SHA256}, got {actual}",
    )
    return actual


def check_manifest_and_evaluation(
    run_dir: Path,
    dataset: str,
    system: str,
    seed: int,
    *,
    rehearsal: bool,
) -> tuple[Manifest, TrainingRecord, Evaluation]:
    manifest = cast(Manifest, read_json(run_dir / "launch-manifest.json"))
    training = cast(TrainingRecord, read_json(run_dir / "training.json"))
    evaluation = cast(Evaluation, read_json(run_dir / "evaluation.json"))
    require(
        manifest.get("source_commit") == EXPECTED_SOURCE_COMMIT,
        f"{run_dir}: source_commit must be {EXPECTED_SOURCE_COMMIT}",
    )
    require(
        manifest.get("dataset") == dataset and evaluation.get("dataset") == dataset,
        f"{run_dir}: dataset does not match {dataset}",
    )
    require(
        manifest.get("system") == system and training.get("system") == system,
        f"{run_dir}: system does not match {system}",
    )
    manifest_seed = manifest.get("training_seed", manifest.get("seed"))
    require(
        manifest_seed == seed and training.get("training_seed") == seed,
        f"{run_dir}: expected training seed {seed}",
    )
    expected_loader_seed = 42975 + seed
    require(
        manifest.get("loader_seed") == expected_loader_seed
        and training.get("loader_seed") == expected_loader_seed,
        f"{run_dir}: loader seed must be {expected_loader_seed}",
    )
    expected_config = f"models/lace/configs/training/lace_{dataset}.yaml"
    require(
        manifest.get("config") == expected_config,
        f"{run_dir}: config must be {expected_config}",
    )
    if not rehearsal:
        require(
            training.get("epochs") == 50 and training.get("max_updates") is None,
            f"{run_dir}: full-run training inputs must request 50 epochs",
        )
    require(
        bool(manifest.get("rehearsal_only")) == rehearsal,
        f"{run_dir}: rehearsal_only must be {rehearsal}",
    )

    weights = run_dir / "raw-final.pt"
    require(weights.is_file(), f"{run_dir}: raw-final.pt is missing")
    actual_weights_sha = sha256(weights)
    require(
        evaluation.get("weights_sha256") == actual_weights_sha,
        f"{run_dir}: evaluation weights_sha256 differs from raw-final.pt",
    )
    require(
        training.get("raw_final_weights_sha256") == actual_weights_sha,
        f"{run_dir}: training raw_final_weights_sha256 differs from raw-final.pt",
    )
    manifest_weights_sha = manifest.get("artifacts", {}).get("raw_final_weights_sha256")
    if manifest_weights_sha is not None:
        require(
            manifest_weights_sha == actual_weights_sha,
            f"{run_dir}: manifest raw weight hash differs from raw-final.pt",
        )

    require(
        evaluation.get("test_layouts") == EXPECTED_TEST_LAYOUTS[dataset],
        f"{run_dir}: test_layouts must be {EXPECTED_TEST_LAYOUTS[dataset]}",
    )
    settings = evaluation.get("settings")
    require(isinstance(settings, dict), f"{run_dir}: evaluation settings are missing")
    for key, expected in EXPECTED_SETTINGS.items():
        require(
            cast(EvaluationSettings, settings).get(key) == expected,
            f"{run_dir}: evaluation setting {key} must be {expected!r}",
        )
    for key, expected in EXPECTED_FID[dataset].items():
        require(
            cast(EvaluationSettings, settings).get(key) == expected,
            f"{run_dir}: {key} must match the criterion ({expected})",
        )

    tasks = evaluation.get("tasks")
    require(
        isinstance(tasks, dict) and set(tasks) == set(TASK_METRICS),
        f"{run_dir}: tasks must be exactly {sorted(TASK_METRICS)}",
    )
    for task, metric_names in TASK_METRICS.items():
        values = cast(MetricValues, tasks)[task]
        require(
            isinstance(values, list) and len(values) == len(metric_names),
            f"{run_dir}: {task} must have {len(metric_names)} metrics",
        )
        for value in values:
            require(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value)),
                f"{run_dir}: {task} contains a non-finite or non-numeric metric",
            )
    return manifest, training, evaluation


def get_seed_dirs(dataset_root: Path, system: str) -> dict[int, Path]:
    system_root = dataset_root / system
    found: dict[int, Path] = {}
    if not system_root.is_dir():
        return found
    for path in system_root.iterdir():
        match = re.fullmatch(r"seed(\d+)", path.name)
        if match and path.is_dir():
            found[int(match.group(1))] = path
    return found


def package_completion(run_dir: Path, expected_updates: int) -> JsonObject:
    checkpoints = sorted(
        p
        for p in run_dir.glob("lightning_logs/**/checkpoints/*.ckpt")
        if not p.name.startswith("last")
    )
    require(bool(checkpoints), f"{run_dir}: no top-k trainer checkpoint found")
    import torch

    candidates: list[tuple[int, int | None, Path]] = []
    for checkpoint in checkpoints:
        try:
            record = torch.load(checkpoint, map_location="cpu", weights_only=False)
        except Exception as exc:  # the artifact itself is the measured proof source
            raise ScoringError(
                f"cannot read trainer checkpoint {checkpoint}: {exc}"
            ) from exc
        step = record.get("global_step") if isinstance(record, dict) else None
        epoch = record.get("epoch") if isinstance(record, dict) else None
        require(isinstance(step, int), f"{checkpoint}: global_step is missing")
        candidates.append(
            (cast(int, step), epoch if isinstance(epoch, int) else None, checkpoint)
        )
    step, epoch, checkpoint = max(candidates, key=lambda item: item[0])
    require(
        step == expected_updates,
        f"{run_dir}: measured checkpoint global_step {step}; expected {expected_updates}",
    )
    return {
        "source": "Lightning top-k trainer checkpoint global_step",
        "path": str(checkpoint),
        "global_step": step,
        "checkpoint_epoch": epoch,
        "expected_updates": expected_updates,
    }


def original_completion(
    dataset: str,
    seed: int,
    logs_root: Path,
) -> JsonObject:
    matches = sorted(logs_root.glob(f"{dataset}-original-seed{seed}-*.out"))
    require(
        len(matches) == 1,
        f"expected one vendor log for {dataset} original seed {seed}; found {len(matches)}",
    )
    log_path = matches[0]
    data = log_path.read_bytes()
    progress = list(PROGRESS_RE.finditer(data))
    require(bool(progress), f"{log_path}: no vendor epoch/batch progress was recorded")
    match = progress[-1]
    epoch, batch, total = (int(part) for part in match.groups())
    expected_total = EXPECTED_BATCHES_PER_EPOCH[dataset]
    expected_epoch = 49
    require(
        epoch == expected_epoch and batch == expected_total and total == expected_total,
        f"{log_path}: last vendor progress is epoch {epoch}, batch {batch}/{total}; "
        f"expected epoch {expected_epoch}, batch {expected_total}/{expected_total}",
    )
    return {
        "source": "vendor tqdm log final epoch and batch",
        "path": str(log_path),
        "last_epoch_zero_based": epoch,
        "last_batch": batch,
        "batches_in_epoch": total,
        "measured_updates": (epoch + 1) * total,
        "expected_updates": EXPECTED_UPDATES[dataset],
    }


def validate_shared_settings(records: list[tuple[str, JsonObject]]) -> None:
    reference_name, reference = records[0]
    canonical = json.dumps(reference, sort_keys=True, separators=(",", ":"))
    for name, settings in records[1:]:
        require(
            json.dumps(settings, sort_keys=True, separators=(",", ":")) == canonical,
            f"evaluation settings differ: {reference_name} vs {name}",
        )
