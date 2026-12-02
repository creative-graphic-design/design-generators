"""Build one production loss artifact from dataset/system/seed run directories."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Final

from loss_envelope import required_counts
from loss_envelope_analysis import compare_loss_envelope

_REPO_ROOT = Path(__file__).resolve().parents[4]
_FIXED_EXECUTION_SURFACES: Final[dict[str, tuple[str, ...]]] = {
    "original": (
        "vendor/flex-dm",
        "models/flex-dm/tests/vendor_parity/run_flex_dm_loss_stream.py",
        "models/flex-dm/tests/vendor_parity/training_reference.py",
        "models/flex-dm/tests/vendor_parity/capture_flex_dm_training_s4.py",
        "models/flex-dm/tests/vendor_parity/loss_envelope.py",
        "models/flex-dm/configs/training/flex_dm_crello.yaml",
        "models/flex-dm/configs/training/flex_dm_rico.yaml",
        "lib/laygen/src/laygen/__init__.py",
        "lib/laygen/src/laygen/common/__init__.py",
        "lib/laygen/src/laygen/common/bbox.py",
        "lib/laygen/src/laygen/common/conditions.py",
        "lib/laygen/src/laygen/common/enums.py",
        "lib/laygen/src/laygen/common/labels.py",
        "lib/laygen/src/laygen/common/layout_keys.py",
        "lib/laygen/src/laygen/common/model_card.py",
        "lib/laygen/src/laygen/common/serialization.py",
        "lib/laygen/src/laygen/common/tokenization.py",
        "lib/laygen/src/laygen/common/testing.py",
        "pyproject.toml",
        "uv.lock",
        "models/flex-dm/pyproject.toml",
        "lib/traingen/pyproject.toml",
        "lib/traingen-parity/pyproject.toml",
        "lib/laygen/pyproject.toml",
    ),
    "package": (
        "models/flex-dm/tests/vendor_parity/run_flex_dm_loss_stream.py",
        "models/flex-dm/tests/vendor_parity/training_reference.py",
        "models/flex-dm/tests/vendor_parity/capture_flex_dm_training_s4.py",
        "models/flex-dm/tests/vendor_parity/loss_envelope.py",
        "models/flex-dm/configs/training/flex_dm_crello.yaml",
        "models/flex-dm/configs/training/flex_dm_rico.yaml",
        "lib/laygen/src/laygen/__init__.py",
        "lib/laygen/src/laygen/common/__init__.py",
        "lib/laygen/src/laygen/common/bbox.py",
        "lib/laygen/src/laygen/common/conditions.py",
        "lib/laygen/src/laygen/common/enums.py",
        "lib/laygen/src/laygen/common/labels.py",
        "lib/laygen/src/laygen/common/layout_keys.py",
        "lib/laygen/src/laygen/common/model_card.py",
        "lib/laygen/src/laygen/common/serialization.py",
        "lib/laygen/src/laygen/common/tokenization.py",
        "lib/laygen/src/laygen/common/testing.py",
        "pyproject.toml",
        "uv.lock",
        "models/flex-dm/pyproject.toml",
        "lib/traingen/pyproject.toml",
        "lib/traingen-parity/pyproject.toml",
        "lib/laygen/pyproject.toml",
    ),
}
_MODULE_ROOTS: Final[dict[str, tuple[str, ...]]] = {
    "flex_dm": ("models", "flex-dm", "src", "flex_dm"),
    "traingen": ("lib", "traingen", "src", "traingen"),
    "traingen_parity": ("lib", "traingen-parity", "src", "traingen_parity"),
}


def _current_head() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=_REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _run_head_provenance(
    system: str,
    run_head_sha: str,
    analysis_head_sha: str,
    git_root: Path,
    module_paths: list[str],
) -> dict[str, object]:
    git_root = git_root.resolve()
    if git_root != _REPO_ROOT.resolve():
        raise ValueError(
            f"{system} run records a different repository root: {git_root}"
        )

    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", run_head_sha, analysis_head_sha],
        cwd=_REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if ancestor.returncode == 1:
        raise ValueError(
            f"{system} run head {run_head_sha} is not an ancestor of analysis "
            f"HEAD {analysis_head_sha}"
        )
    if ancestor.returncode != 0:
        raise RuntimeError(
            f"could not verify {system} run head {run_head_sha}: "
            f"{ancestor.stderr.strip()}"
        )

    module_tree = subprocess.run(
        [
            "git",
            "ls-tree",
            "-r",
            "-z",
            "--name-only",
            run_head_sha,
            "--",
            *module_paths,
        ],
        cwd=git_root,
        check=True,
        capture_output=True,
        text=True,
    )
    tree_paths = set(module_tree.stdout.split("\0")) - {""}
    missing_module_paths = sorted(set(module_paths) - tree_paths)
    if missing_module_paths:
        raise ValueError(
            f"{system} run head {run_head_sha} does not contain recorded modules: "
            f"{missing_module_paths}"
        )

    surface_paths = sorted(set(_FIXED_EXECUTION_SURFACES[system]) | set(module_paths))
    diff = subprocess.run(
        [
            "git",
            "diff",
            "--name-status",
            "--no-renames",
            "-z",
            run_head_sha,
            analysis_head_sha,
            "--",
            *surface_paths,
        ],
        cwd=git_root,
        check=True,
        capture_output=True,
        text=True,
    )
    fields = diff.stdout.split("\0")
    changed_paths = [
        {"status": fields[index], "path": fields[index + 1]}
        for index in range(0, len(fields) - 1, 2)
    ]
    surface_diff = {
        "unchanged": not changed_paths,
        "changed_paths": changed_paths,
    }
    if changed_paths:
        raise ValueError(
            f"{system} execution surface changed between run head "
            f"{run_head_sha} and analysis HEAD {analysis_head_sha}: "
            f"{changed_paths}"
        )

    return {
        "git_head_sha": run_head_sha,
        "analysis_head_sha": analysis_head_sha,
        "execution_surface_paths": list(surface_paths),
        "surface_diff": surface_diff,
    }


def _read_package_updates(path: Path, expected: int) -> list[float]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(rows) != expected or [row.get("update") for row in rows] != list(
        range(1, expected + 1)
    ):
        raise ValueError(f"{path} does not contain the required ordered updates")
    return [float(row["objective"]) for row in rows]


def _discovered_seeds(runs_root: Path, dataset: str, system: str) -> list[int]:
    system_dir = runs_root / dataset / system
    seeds: list[int] = []
    for path in system_dir.glob("seed-*"):
        match = re.fullmatch(r"seed-(0|[1-9][0-9]*)", path.name)
        if match is None or path.is_symlink() or not path.is_dir():
            raise ValueError(
                f"{dataset} {system} has an invalid seed entry: {path.name}"
            )

        seed = int(match.group(1))
        if seed in seeds:
            raise ValueError(f"{dataset} {system} has duplicate seed value: {seed}")
        seeds.append(seed)

    if len(seeds) < 3:
        raise ValueError(f"{dataset} {system} requires at least three seed runs")

    return sorted(seeds)


def _validate_module_paths(
    manifest: dict[str, object], run_dir: Path, git_root: Path
) -> list[str]:
    module_paths = manifest.get("package_module_paths")
    if not isinstance(module_paths, dict) or not module_paths:
        raise ValueError(f"{run_dir} has no recorded module paths")

    relative_paths: list[str] = []
    for module_name, module_path in module_paths.items():
        if not isinstance(module_name, str) or not all(
            part.isidentifier() for part in module_name.split(".")
        ):
            raise ValueError(
                f"{run_dir} records an invalid module name: {module_name!r}"
            )
        namespace = module_name.split(".", maxsplit=1)[0]
        root_components = _MODULE_ROOTS.get(namespace)
        if root_components is None or not isinstance(module_path, str):
            raise ValueError(
                f"{run_dir} records a module without a declared repository root: "
                f"{module_name!r}"
            )

        try:
            absolute_path = Path(module_path).resolve()
            relative_path = absolute_path.relative_to(git_root.resolve())
        except ValueError as error:
            raise ValueError(f"{run_dir} records an out-of-worktree module") from error
        root_path = git_root.joinpath(*root_components).resolve()
        try:
            module_relative_path = absolute_path.relative_to(root_path)
        except ValueError as error:
            raise ValueError(
                f"{run_dir} records {module_name!r} outside its declared repository root: "
                f"{relative_path.as_posix()}"
            ) from error
        module_parts = module_name.split(".")[1:]
        if module_parts:
            module_file = Path(*module_parts).with_suffix(".py")
            package_file = Path(*module_parts) / "__init__.py"
            expected_paths = {module_file, package_file}
        else:
            expected_paths = {Path("__init__.py")}
        if module_relative_path not in expected_paths:
            raise ValueError(
                f"{run_dir} records {module_name!r} outside its declared repository root: "
                f"{relative_path.as_posix()}"
            )

        relative_paths.append(relative_path.as_posix())

    return sorted(set(relative_paths))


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
) -> tuple[dict[str, object], list[float], list[int] | None, list[str]]:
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
    module_paths = _validate_module_paths(manifest, run_dir, git_root)
    for digest_key in ("s4_stream_sha256", "update_sample_ids_sha256"):
        digest = manifest.get(digest_key)
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"{run_dir} has an invalid {digest_key}")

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
        return manifest, losses, steps, module_paths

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
        module_paths,
    )


def _analyze_dataset(
    runs_root: Path, dataset: str, analysis_head_sha: str | None = None
) -> dict[str, object]:
    counts = required_counts(dataset)
    run_records = {system: {} for system in ("original", "package")}
    losses = {system: {} for system in ("original", "package")}
    native_steps = {}
    wiring = {}
    source_provenance = {system: {} for system in run_records}
    if analysis_head_sha is None:
        analysis_head_sha = _current_head()

    seed_lists = {
        system: _discovered_seeds(runs_root, dataset, system) for system in run_records
    }
    missing_original_seeds = sorted(
        set(seed_lists["package"]) - set(seed_lists["original"])
    )
    if missing_original_seeds:
        raise ValueError(
            f"{dataset} package seeds have no matching original runs: "
            f"{missing_original_seeds}"
        )

    for system in run_records:
        for seed in seed_lists[system]:
            manifest, values, steps, module_paths = _load_run(
                runs_root, dataset, system, seed
            )
            run_records[system][seed] = manifest
            losses[system][seed] = values
            if steps is not None:
                native_steps[seed] = steps
            source_provenance[system][seed] = _run_head_provenance(
                system,
                str(manifest["git_head_sha"]),
                analysis_head_sha,
                Path(str(manifest["git_top_level"])),
                module_paths,
            )
            current_wiring = manifest["production_wiring"]
            if system in wiring and wiring[system] != current_wiring:
                raise ValueError(f"{dataset} {system} production wiring varies by seed")
            wiring[system] = current_wiring

    for seed in sorted(set(seed_lists["original"]) & set(seed_lists["package"])):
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
        "seed_ids": seed_lists,
        "analysis_head_sha": analysis_head_sha,
        "envelope": envelope,
        "native_original_logger_steps": native_steps,
        "production_wiring": wiring,
        "run_provenance": {
            system: {
                seed: {
                    **source_provenance[system][seed],
                    "s4_stream_sha256": run_records[system][seed]["s4_stream_sha256"],
                    "update_sample_ids_sha256": run_records[system][seed][
                        "update_sample_ids_sha256"
                    ],
                    "tf32_settings": run_records[system][seed]["tf32_settings"],
                    "checkpoint_provenance": run_records[system][seed][
                        "checkpoint_provenance"
                    ],
                }
                for seed in seed_lists[system]
            }
            for system in run_records
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    analysis_head_sha = _current_head()
    datasets = {
        dataset: _analyze_dataset(args.runs_root, dataset, analysis_head_sha)
        for dataset in ("crello", "rico")
    }
    passed = all(result["envelope"]["passed"] for result in datasets.values())
    artifact = {
        "status": "passed" if passed else "failed",
        "analysis_head_sha": analysis_head_sha,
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
