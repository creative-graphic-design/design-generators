#!/usr/bin/env python3
"""Score LACE full-run evaluation envelopes without GPU use."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import re
import sys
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


def score_dataset(
    dataset_root: Path,
    dataset: str,
    logs_root: Path,
    *,
    rehearsal: bool = False,
) -> JsonObject:
    require(dataset in EXPECTED_TEST_LAYOUTS, f"unknown dataset {dataset}")
    if rehearsal:
        run_dirs = {system: dataset_root / system for system in ("original", "package")}
        seeds = [0]
        require(
            all(path.is_dir() for path in run_dirs.values()),
            f"{dataset_root}: expected original and package rehearsal directories",
        )
    else:
        system_dirs = {
            system: get_seed_dirs(dataset_root, system)
            for system in ("original", "package")
        }
        require(
            system_dirs["original"].keys() == system_dirs["package"].keys(),
            f"{dataset}: systems have different training seed sets",
        )
        seeds = sorted(system_dirs["original"])
        require(
            seeds in ([0, 1, 2], [0, 1, 2, 3]),
            f"{dataset}: expected seeds [0, 1, 2] or [0, 1, 2, 3], got {seeds}",
        )
        run_dirs = {system: system_dirs[system] for system in ("original", "package")}

    loaded: dict[str, dict[int, Evaluation]] = {"original": {}, "package": {}}
    settings_records: list[tuple[str, JsonObject]] = []
    completion: dict[str, dict[str, JsonObject]] = {"original": {}, "package": {}}
    weight_hashes: dict[str, dict[int, str]] = {"original": {}, "package": {}}

    for system in ("original", "package"):
        for seed in seeds:
            run_dir = (
                cast(Path, run_dirs[system])
                if rehearsal
                else cast(dict[int, Path], run_dirs[system])[seed]
            )
            manifest, training, evaluation = check_manifest_and_evaluation(
                run_dir, dataset, system, seed, rehearsal=rehearsal
            )
            loaded[system][seed] = evaluation
            settings_records.append(
                (f"{system} seed {seed}", cast(JsonObject, evaluation["settings"]))
            )
            weight_hashes[system][seed] = evaluation["weights_sha256"]
            if not rehearsal:
                expected_updates = EXPECTED_UPDATES[dataset]
                if system == "package":
                    proof = package_completion(run_dir, expected_updates)
                else:
                    proof = original_completion(dataset, seed, logs_root)
                completion[system][str(seed)] = proof

    validate_shared_settings(settings_records)
    if not rehearsal and seeds == [0, 1, 2, 3]:
        initial_misses = 0
        for task, names in TASK_METRICS.items():
            for index, _ in enumerate(names):
                original = [
                    float(loaded["original"][seed]["tasks"][task][index])
                    for seed in (0, 1, 2)
                ]
                package = [
                    float(loaded["package"][seed]["tasks"][task][index])
                    for seed in (0, 1, 2)
                ]
                if max(min(original), min(package)) > min(max(original), max(package)):
                    initial_misses += 1
        require(
            initial_misses > 0,
            f"{dataset}: seed-3 extension is not allowed because seeds 0-2 pass all metrics",
        )
    metric_result: JsonObject = {}
    preview: JsonObject = {}
    missed = 0
    for task, names in TASK_METRICS.items():
        for index, name in enumerate(names):
            values = {
                system: [
                    float(loaded[system][seed]["tasks"][task][index]) for seed in seeds
                ]
                for system in ("original", "package")
            }
            if rehearsal:
                preview[f"{task}.{name}"] = values
                continue
            ranges = {system: [min(vals), max(vals)] for system, vals in values.items()}
            intersects = max(ranges["original"][0], ranges["package"][0]) <= min(
                ranges["original"][1], ranges["package"][1]
            )
            missed += int(not intersects)
            paired_diffs = [
                abs(
                    float(loaded["original"][seed]["tasks"][task][index])
                    - float(loaded["package"][seed]["tasks"][task][index])
                )
                for seed in seeds
            ]
            metric_result[f"{task}.{name}"] = {
                "original_seed_values": values["original"],
                "package_seed_values": values["package"],
                "original_range": ranges["original"],
                "package_range": ranges["package"],
                "ranges_intersect_inclusively": intersects,
                "report_only_largest_paired_abs_difference": max(paired_diffs),
            }

    paired_weights = {
        str(seed): weight_hashes["original"][seed] == weight_hashes["package"][seed]
        for seed in seeds
    }
    if rehearsal:
        return {
            "dataset": dataset,
            "classification": "REHEARSAL_NOT_A_RESULT",
            "result": False,
            "seeds": seeds,
            "paired_final_weights_identical_report_only": paired_weights,
            "metric_preview_unscored": preview,
        }

    status = (
        "pass"
        if missed == 0
        else ("seed3_required" if seeds == [0, 1, 2] else "s5-partial")
    )
    return {
        "dataset": dataset,
        "classification": status,
        "result": True,
        "seeds": seeds,
        "metric_count": len(TASK_METRICS["uncond"])
        + sum(
            len(metrics) for task, metrics in TASK_METRICS.items() if task != "uncond"
        ),
        "metrics_passing": len(metric_result) - missed,
        "metrics_missing": missed,
        "paired_final_weights_identical_report_only": paired_weights,
        "completion_proof": completion,
        "metrics": metric_result,
    }


def score_root(
    root: Path,
    criterion: Path,
    logs_root: Path,
    *,
    datasets: list[str] | None = None,
    rehearsal: bool = False,
) -> JsonObject:
    criterion_hash = check_criterion(criterion)
    selected = datasets or ["publaynet", "rico25"]
    results: JsonObject = {}
    for dataset in selected:
        dataset_root = root if rehearsal else root / dataset
        results[dataset] = score_dataset(
            dataset_root, dataset, logs_root, rehearsal=rehearsal
        )
    return {
        "schema_version": 1,
        "criterion_sha256": criterion_hash,
        "source_commit": EXPECTED_SOURCE_COMMIT,
        "mode": "rehearsal-not-a-result" if rehearsal else "full-run-result",
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "datasets": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--criterion", type=Path, required=True)
    parser.add_argument("--logs-root", type=Path, required=True)
    parser.add_argument("--dataset", choices=("publaynet", "rico25"), action="append")
    parser.add_argument("--mode", choices=("result", "rehearsal"), default="result")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    # Checkpoint inspection must never initialize or use a GPU.
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    try:
        result = score_root(
            args.root,
            args.criterion,
            args.logs_root,
            datasets=args.dataset,
            rehearsal=args.mode == "rehearsal",
        )
    except ScoringError as exc:
        print(f"score_full_runs: REFUSED: {exc}", file=sys.stderr)
        return 2
    rendered = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(rendered)
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
