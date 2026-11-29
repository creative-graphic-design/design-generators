"""Build one production loss artifact from dataset/system/seed run directories."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from loss_envelope import compare_loss_envelope, required_counts


def _read_package_updates(path: Path, expected: int) -> list[float]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(rows) != expected or [row.get("update") for row in rows] != list(
        range(1, expected + 1)
    ):
        raise ValueError(f"{path} does not contain the required ordered updates")
    return [float(row["objective"]) for row in rows]


def _read_original_epoch_losses(
    log_dir: Path, expected: int
) -> tuple[list[float], list[int]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from tensorboard.util import tensor_util

    train_log_dir = log_dir / "train"
    accumulator = EventAccumulator(str(train_log_dir), size_guidance={"tensors": 0})
    accumulator.Reload()
    try:
        values = accumulator.Tensors("epoch_loss")
    except KeyError as error:
        raise ValueError(f"{train_log_dir} has no epoch_loss tensor events") from error
    steps = [int(value.step) for value in values]
    expected_steps = list(range(expected))
    if steps != expected_steps:
        raise ValueError(
            f"{train_log_dir} must contain epoch_loss at native steps {expected_steps}"
        )
    losses = [float(tensor_util.make_ndarray(value.tensor_proto)) for value in values]
    return losses, steps


def _load_run(
    runs_root: Path, dataset: str, system: str, seed: int
) -> tuple[dict[str, object], list[float], list[int] | None]:
    run_dir = runs_root / dataset / system / f"seed-{seed}"
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    counts = required_counts(dataset)
    if (
        manifest.get("status") != "passed"
        or manifest.get("system") != system
        or manifest.get("dataset") != dataset
        or manifest.get("seed") != seed
        or manifest.get("git_worktree_clean") is not True
        or manifest.get("decision_eligible") is not True
        or manifest.get("updates") != counts["updates"]
        or manifest.get("recorded_update_count") != counts["updates"]
        or manifest.get("required_counts") != counts
    ):
        raise ValueError(f"{run_dir} is not a clean, full-count decision run")

    checkpoint = manifest.get("checkpoint_provenance")
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("conversion_report_strict") is not True
        or not isinstance(checkpoint.get("original_best_checkpoint_path"), str)
        or not checkpoint["original_best_checkpoint_path"]
        or not isinstance(checkpoint.get("original_best_checkpoint_sha256"), str)
        or len(checkpoint["original_best_checkpoint_sha256"]) != 64
        or checkpoint.get("original_best_checkpoint_sha256")
        != checkpoint.get("conversion_report_source_checkpoint_sha256")
        or not isinstance(checkpoint.get("package_model_safetensors_sha256"), str)
        or len(checkpoint["package_model_safetensors_sha256"]) != 64
        or any(
            character not in "0123456789abcdef"
            for character in checkpoint["original_best_checkpoint_sha256"]
        )
        or any(
            character not in "0123456789abcdef"
            for character in checkpoint["package_model_safetensors_sha256"]
        )
    ):
        raise ValueError(f"{run_dir} has invalid checkpoint provenance")

    git_root = Path(str(manifest["git_top_level"])).resolve()
    for module_path in manifest["package_module_paths"].values():
        try:
            Path(module_path).resolve().relative_to(git_root)
        except ValueError as error:
            raise ValueError(f"{run_dir} records an out-of-worktree module") from error

    ids_path = run_dir / "update-sample-ids.jsonl"
    ids_payload = ids_path.read_bytes()
    ids_digest = hashlib.sha256(ids_payload).hexdigest()
    if len(ids_payload.splitlines()) != counts["updates"]:
        raise ValueError(f"{run_dir} does not record batch IDs for every update")
    if ids_digest != manifest.get("update_sample_ids_sha256"):
        raise ValueError(f"{run_dir} batch-ID record differs from its manifest")

    if system == "original":
        losses, steps = _read_original_epoch_losses(
            run_dir / "original-cli-run" / "logs", counts["epochs"]
        )
        return manifest, losses, steps

    objective_path = run_dir / "update-objectives.jsonl"
    if hashlib.sha256(objective_path.read_bytes()).hexdigest() != manifest.get(
        "update_objectives_sha256"
    ):
        raise ValueError(f"{run_dir} objective record differs from its manifest")
    if manifest.get("recorded_objective_count") != counts["updates"]:
        raise ValueError(
            f"{run_dir} objective count differs from the required interval"
        )
    return (
        manifest,
        _read_package_updates(objective_path, counts["updates"]),
        None,
    )


def _analyze_dataset(runs_root: Path, dataset: str) -> dict[str, object]:
    counts = required_counts(dataset)
    run_records = {system: {} for system in ("original", "package")}
    losses = {system: {} for system in ("original", "package")}
    native_steps = {}
    wiring = {}
    revisions = set()

    for system in run_records:
        for seed in (0, 1, 2):
            manifest, values, steps = _load_run(runs_root, dataset, system, seed)
            run_records[system][seed] = manifest
            losses[system][seed] = values
            if steps is not None:
                native_steps[seed] = steps
            revisions.add(manifest["git_head_sha"])
            current_wiring = manifest["production_wiring"]
            if system in wiring and wiring[system] != current_wiring:
                raise ValueError(f"{dataset} {system} production wiring varies by seed")
            wiring[system] = current_wiring

    if len(revisions) != 1:
        raise ValueError(f"{dataset} runs do not share one committed source revision")
    for seed in (0, 1, 2):
        original = run_records["original"][seed]
        package = run_records["package"][seed]
        if (
            original["s4_stream_sha256"] != package["s4_stream_sha256"]
            or original["update_sample_ids_sha256"]
            != package["update_sample_ids_sha256"]
        ):
            raise ValueError(
                f"{dataset} seed {seed} did not consume the same S4 stream"
            )
        original_checkpoint = original["checkpoint_provenance"][
            "original_best_checkpoint_sha256"
        ]
        package_checkpoint = package["checkpoint_provenance"][
            "conversion_report_source_checkpoint_sha256"
        ]
        if original_checkpoint != package_checkpoint:
            raise ValueError(
                f"{dataset} seed {seed} source checkpoint differs between systems"
            )

    envelope = compare_loss_envelope(losses["original"], losses["package"], dataset)
    return {
        "required_counts": counts,
        "source_revision": revisions.pop(),
        "envelope": envelope,
        "native_original_logger_steps": native_steps,
        "production_wiring": wiring,
        "run_provenance": {
            system: {
                seed: {
                    "s4_stream_sha256": run_records[system][seed]["s4_stream_sha256"],
                    "update_sample_ids_sha256": run_records[system][seed][
                        "update_sample_ids_sha256"
                    ],
                    "tf32_settings": run_records[system][seed]["tf32_settings"],
                    "checkpoint_provenance": run_records[system][seed][
                        "checkpoint_provenance"
                    ],
                }
                for seed in (0, 1, 2)
            }
            for system in run_records
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    datasets = {
        dataset: _analyze_dataset(args.runs_root, dataset)
        for dataset in ("crello", "rico")
    }
    passed = all(result["envelope"]["passed"] for result in datasets.values())
    artifact = {
        "status": "passed" if passed else "failed",
        "minimum_updates": 1500,
        "datasets": datasets,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(artifact, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(artifact, sort_keys=True), flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
