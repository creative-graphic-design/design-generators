"""Collect production objective traces and compare matched RALF runs.

Each command in the run specification must use its production training entry
point and write the trace files named by the environment variables below. The
trace contract records the exact optimizer objective, update count, batch
identity, native logger index, and logger smoothing rule.

The protocol requires at least 1,500 completed optimizer updates per seed and
optimizer. It passes when the median package seed summary is inside the
inclusive expanded range of the original seed summaries. The approximate
false-reject note from docs/training-reproduction.md:198 is: "At the three-seed
minimum, under a screening model that treats this package summary as one
independent draw from the distribution of original per-seed summaries, the
approximate false-reject rate is 13% (87% pass)."
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

ROOT = Path(__file__).resolve().parents[4]
# Seed count, update minimum, and inclusive range rule: docs/training-reproduction.md:192, 196-198.
MINIMUM_UPDATES = 1500
SYSTEMS = ("original", "package")
SMOOTHING_RULES = ("none", "arithmetic_mean_since_previous_log")
FALSE_REJECT_NOTE = (
    "At the three-seed minimum, under a screening model that treats this "
    "package summary as one independent draw from the distribution of "
    "original per-seed summaries, the approximate false-reject rate is "
    "13% (87% pass)."
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_rows(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number}: each trace row must be an object")
        rows.append(value)
    if not rows:
        raise ValueError(f"trace is empty: {path}")
    return rows


def _safe_directory(root: Path, value: object) -> Path:
    if not isinstance(value, str):
        raise ValueError("each run needs a relative output_dir")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("run output_dir must stay beneath --output-dir")
    result = (root / relative).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError("run output_dir escapes --output-dir")
    return result


def _validate_specs(specs: object) -> list[dict[str, object]]:
    if not isinstance(specs, list) or not all(isinstance(row, dict) for row in specs):
        raise ValueError("run specification must contain a runs array")
    runs = cast(list[dict[str, object]], specs)
    if len(runs) < 6:
        raise ValueError("provide at least three matched seeds for both systems")
    seen: set[tuple[str, int]] = set()
    for run in runs:
        system = run.get("system")
        seed = run.get("seed")
        command = run.get("command")
        cwd = run.get("cwd")
        output_dir = run.get("output_dir")
        if (
            system not in SYSTEMS
            or type(seed) is not int
            or not isinstance(command, list)
            or not command
            or not all(isinstance(arg, str) for arg in command)
            or not isinstance(cwd, str)
            or not Path(cwd).is_absolute()
            or not isinstance(output_dir, str)
        ):
            raise ValueError(
                "each run needs system, integer seed, command, absolute cwd, and output_dir"
            )
        key = (cast(str, system), seed)
        if key in seen:
            raise ValueError(f"duplicate run specification: {key}")
        seen.add(key)
    seeds = {seed for _, seed in seen}
    if len(seeds) < 3 or any(
        (system, seed) not in seen for system in SYSTEMS for seed in seeds
    ):
        raise ValueError(
            "original and package runs must use the same three or more seeds"
        )
    return runs


def _load_run_specs(path: Path) -> list[dict[str, object]]:
    """Load run specs and resolve the portable repository-root cwd placeholder."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("run specification must be an object")
    specs = payload.get("runs")
    if not isinstance(specs, list):
        raise ValueError("run specification must contain a runs array")

    resolved: list[object] = []
    for run in specs:
        if isinstance(run, dict) and run.get("cwd") == "<repository-root>":
            resolved.append({**run, "cwd": str(ROOT)})
        else:
            resolved.append(run)

    return _validate_specs(resolved)


def _run_commands(
    runs: Sequence[Mapping[str, object]], output: Path, minimum_updates: int
) -> list[dict[str, object]]:
    outputs: list[dict[str, object]] = []
    destinations: set[Path] = set()
    prepared: list[tuple[Mapping[str, object], Path]] = []
    for run in runs:
        directory = _safe_directory(output, run["output_dir"])
        if directory in destinations or directory.exists():
            raise ValueError(f"run output directory repeats or exists: {directory}")
        destinations.add(directory)
        prepared.append((run, directory))

    for run, directory in prepared:
        system = cast(str, run["system"])
        seed = cast(int, run["seed"])
        directory.mkdir(parents=True)
        updates_path = directory / "updates.jsonl"
        events_path = directory / "logger-events.jsonl"
        environment = os.environ.copy()
        environment.update(
            {
                "RALF_OBJECTIVE_SYSTEM": system,
                "RALF_OBJECTIVE_SEED": str(seed),
                "RALF_OBJECTIVE_MINIMUM_UPDATES": str(minimum_updates),
                "RALF_OBJECTIVE_UPDATES_PATH": str(updates_path),
                "RALF_OBJECTIVE_LOGGER_EVENTS_PATH": str(events_path),
            }
        )
        command = cast(list[str], run["command"])
        completed = subprocess.run(
            command,
            cwd=cast(str, run["cwd"]),
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        (directory / "stdout.txt").write_text(completed.stdout or "", encoding="utf-8")
        (directory / "stderr.txt").write_text(completed.stderr or "", encoding="utf-8")
        if completed.returncode:
            raise RuntimeError(
                f"{system} seed {seed} command failed with exit {completed.returncode}; "
                f"logs: {directory.relative_to(output).as_posix()}"
            )
        if not updates_path.is_file() or not events_path.is_file():
            raise RuntimeError(
                f"{system} seed {seed} did not write both objective trace files"
            )
        outputs.append(
            {
                "system": system,
                "seed": seed,
                "command": command,
                "cwd": cast(str, run["cwd"]),
                "updates_path": updates_path,
                "events_path": events_path,
            }
        )
    return outputs


def _metadata(
    rows: Sequence[Mapping[str, object]], *, system: str, seed: int
) -> Mapping[str, object]:
    metadata = rows[0]
    if (
        metadata.get("record") != "metadata"
        or metadata.get("system") != system
        or metadata.get("seed") != seed
        or not isinstance(metadata.get("optimizer"), str)
        or not isinstance(metadata.get("config_sha256"), str)
        or not isinstance(metadata.get("source_commit"), str)
        or not isinstance(metadata.get("smoothing_rule"), str)
    ):
        raise ValueError(f"{system} seed {seed} trace metadata is incomplete")
    if metadata["smoothing_rule"] not in SMOOTHING_RULES:
        raise ValueError(
            f"unsupported logger smoothing rule: {metadata['smoothing_rule']}"
        )
    return metadata


def _updates(
    rows: Sequence[Mapping[str, object]],
    *,
    system: str,
    seed: int,
    minimum_updates: int,
) -> tuple[Mapping[str, object], list[Mapping[str, object]]]:
    metadata = _metadata(rows, system=system, seed=seed)
    updates = list(rows[1:])
    if len(updates) < minimum_updates:
        raise ValueError(
            f"{system} seed {seed} has {len(updates)} optimizer updates; "
            f"requires at least {minimum_updates}"
        )
    for number, row in enumerate(updates, 1):
        if (
            row.get("record") != "update"
            or row.get("optimizer") != metadata["optimizer"]
            or row.get("update") != number
            or not isinstance(row.get("batch_sha256"), str)
            or type(row.get("objective")) not in (int, float)
            or not math.isfinite(cast(float, row["objective"]))
        ):
            raise ValueError(f"{system} seed {seed} has invalid update row {number}")
    return metadata, updates


def _events(
    rows: Sequence[Mapping[str, object]],
    *,
    metadata: Mapping[str, object],
    update_count: int,
    system: str,
    seed: int,
) -> list[Mapping[str, object]]:
    events = list(rows)
    prior_update = 0
    prior_logger_index = -1
    for row in events:
        start = row.get("start_update")
        end = row.get("end_update")
        logger_index = row.get("logger_index")
        if (
            row.get("record") != "logger_event"
            or row.get("optimizer") != metadata["optimizer"]
            or type(start) is not int
            or type(end) is not int
            or type(logger_index) is not int
            or start != prior_update + 1
            or end < start
            or end > update_count
            or logger_index <= prior_logger_index
        ):
            raise ValueError(f"{system} seed {seed} has invalid native logger event")
        smoothing = metadata["smoothing_rule"]
        if smoothing == "none" and end != start:
            raise ValueError("unsmoothed logger events must cover one optimizer update")
        if (
            smoothing == "arithmetic_mean_since_previous_log"
            and start != prior_update + 1
        ):
            raise ValueError("smoothed logger windows must be contiguous")
        if system == "original" and (
            type(row.get("objective")) not in (int, float)
            or not math.isfinite(cast(float, row["objective"]))
        ):
            raise ValueError("original logger event must include its emitted objective")
        prior_update = end
        prior_logger_index = logger_index
    if not events or prior_update != update_count:
        raise ValueError(f"{system} seed {seed} logger events do not cover all updates")
    return events


def _aligned_values(
    original: Mapping[str, object],
    package: Mapping[str, object],
    *,
    seed: int,
    minimum_updates: int,
) -> dict[str, object]:
    original_meta, original_updates = _updates(
        _json_rows(cast(Path, original["updates_path"])),
        system="original",
        seed=seed,
        minimum_updates=minimum_updates,
    )
    package_meta, package_updates = _updates(
        _json_rows(cast(Path, package["updates_path"])),
        system="package",
        seed=seed,
        minimum_updates=minimum_updates,
    )
    if original_meta["optimizer"] != package_meta["optimizer"]:
        raise ValueError(f"seed {seed} optimizer names differ between systems")
    if original_meta["smoothing_rule"] != package_meta["smoothing_rule"]:
        raise ValueError(f"seed {seed} logger smoothing rules differ between systems")
    if len(original_updates) != len(package_updates):
        raise ValueError(f"seed {seed} systems completed different update counts")
    for original_row, package_row in zip(
        original_updates, package_updates, strict=True
    ):
        if original_row["batch_sha256"] != package_row["batch_sha256"]:
            raise ValueError(
                f"seed {seed} train stream differs at update {original_row['update']}"
            )
    original_events = _events(
        _json_rows(cast(Path, original["events_path"])),
        metadata=original_meta,
        update_count=len(original_updates),
        system="original",
        seed=seed,
    )
    package_events = _events(
        _json_rows(cast(Path, package["events_path"])),
        metadata=package_meta,
        update_count=len(package_updates),
        system="package",
        seed=seed,
    )
    if [event["logger_index"] for event in original_events] != [
        event["logger_index"] for event in package_events
    ] or [
        (event["start_update"], event["end_update"]) for event in original_events
    ] != [(event["start_update"], event["end_update"]) for event in package_events]:
        raise ValueError(f"seed {seed} logger indices or smoothing windows differ")
    original_values: list[float] = []
    package_values: list[float] = []
    for original_event in original_events:
        start = cast(int, original_event["start_update"])
        end = cast(int, original_event["end_update"])
        original_values.append(cast(float, original_event["objective"]))
        package_window = [
            cast(float, row["objective"]) for row in package_updates[start - 1 : end]
        ]
        package_value = (
            package_window[0]
            if original_meta["smoothing_rule"] == "none"
            else statistics.mean(package_window)
        )
        package_values.append(package_value)
    return {
        "optimizer": original_meta["optimizer"],
        "source_commits": {
            "original": original_meta["source_commit"],
            "package": package_meta["source_commit"],
        },
        "config_sha256": {
            "original": original_meta["config_sha256"],
            "package": package_meta["config_sha256"],
        },
        "updates": len(original_updates),
        "smoothing_rule": original_meta["smoothing_rule"],
        "logger_indices": [event["logger_index"] for event in original_events],
        "original_values": original_values,
        "package_values": package_values,
        "stream_sha256": hashlib.sha256(
            "".join(cast(str, row["batch_sha256"]) for row in original_updates).encode()
        ).hexdigest(),
    }


def _summarize_seed_values(
    runs: Mapping[int, Mapping[str, object]],
) -> dict[str, object]:
    original_medians = {
        seed: statistics.median(cast(list[float], row["original_values"]))
        for seed, row in runs.items()
    }
    package_medians = {
        seed: statistics.median(cast(list[float], row["package_values"]))
        for seed, row in runs.items()
    }
    lower_original = min(original_medians.values())
    upper_original = max(original_medians.values())
    width = upper_original - lower_original
    package_summary = statistics.median(package_medians.values())
    lower_bound = lower_original - width
    upper_bound = upper_original + width
    return {
        "original_seed_medians": original_medians,
        "package_seed_medians": package_medians,
        "original_range": [lower_original, upper_original],
        "original_width": width,
        "expanded_original_bounds": [lower_bound, upper_bound],
        "package_summary_median": package_summary,
        "passed": lower_bound <= package_summary <= upper_bound,
    }


def _compare(
    outputs: Sequence[Mapping[str, object]], *, minimum_updates: int
) -> dict[str, object]:
    by_seed: dict[int, dict[str, Mapping[str, object]]] = {}
    for run in outputs:
        seed = cast(int, run["seed"])
        by_seed.setdefault(seed, {})[cast(str, run["system"])] = run
    seed_results: dict[int, dict[str, object]] = {}
    by_optimizer: dict[str, dict[int, Mapping[str, object]]] = {}
    for seed, systems in by_seed.items():
        if set(systems) != set(SYSTEMS):
            raise ValueError(f"seed {seed} lacks a matched system")
        aligned = _aligned_values(
            systems["original"],
            systems["package"],
            seed=seed,
            minimum_updates=minimum_updates,
        )
        optimizer = cast(str, aligned["optimizer"])
        by_optimizer.setdefault(optimizer, {})[seed] = aligned
        seed_results[seed] = aligned
    if len(by_seed) < 3:
        raise ValueError(
            "the production comparison requires at least three matched seeds"
        )
    summaries = {
        optimizer: _summarize_seed_values(runs)
        for optimizer, runs in by_optimizer.items()
    }
    for optimizer, runs in by_optimizer.items():
        for field in ("source_commits", "config_sha256"):
            for system in SYSTEMS:
                observed = {
                    cast(Mapping[str, object], row[field])[system]
                    for row in runs.values()
                }
                if len(observed) != 1:
                    raise ValueError(
                        f"{optimizer} {system} {field} differs across matched seeds"
                    )
    return {
        "minimum_updates_per_optimizer": minimum_updates,
        "seed_results": seed_results,
        "optimizer_summaries": summaries,
        "passed": all(cast(bool, summary["passed"]) for summary in summaries.values()),
        "false_reject_note": FALSE_REJECT_NOTE,
    }


def _cpu_smoke() -> dict[str, object]:
    code = (
        "import json,os; "
        "system=os.environ['RALF_OBJECTIVE_SYSTEM']; "
        "seed=int(os.environ['RALF_OBJECTIVE_SEED']); "
        "base=1.0+(seed%3)*0.01+(0.01 if system=='package' else 0.0); "
        "u=[{'record':'metadata','system':system,'seed':seed,'optimizer':'generator',"
        "'source_commit':'smoke','config_sha256':'smoke','smoothing_rule':'arithmetic_mean_since_previous_log'}]; "
        "u += [{'record':'update','optimizer':'generator','update':i,'batch_sha256':str(i),"
        "'objective':base+i*0.001} for i in range(1,4)]; "
        "e=[{'record':'logger_event','optimizer':'generator','logger_index':1,'start_update':1,"
        "'end_update':3,'objective':sum(x['objective'] for x in u[1:])/3}]; "
        "open(os.environ['RALF_OBJECTIVE_UPDATES_PATH'],'w').write(''.join(json.dumps(x)+'\\n' for x in u)); "
        "open(os.environ['RALF_OBJECTIVE_LOGGER_EVENTS_PATH'],'w').write(''.join(json.dumps(x)+'\\n' for x in e))"
    )
    with __import__("tempfile").TemporaryDirectory() as temporary:
        root = Path(temporary)
        runs = [
            {
                "system": system,
                "seed": seed,
                "command": [sys.executable, "-c", code],
                "cwd": str(root),
                "output_dir": f"{system}/seed-{seed}",
            }
            for seed in (1, 2, 3)
            for system in SYSTEMS
        ]
        outputs = _run_commands(runs, root / "runs", minimum_updates=3)
        result = _compare(outputs, minimum_updates=3)
    result.pop("passed", None)
    result.update(run_kind="cpu_smoke", gate_eligible=False)
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-spec", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--minimum-updates", type=int, default=MINIMUM_UPDATES)
    parser.add_argument("--cpu-smoke", action="store_true")
    args = parser.parse_args()
    if args.minimum_updates < MINIMUM_UPDATES and not args.cpu_smoke:
        parser.error("production runs must retain the protocol's 1,500-update minimum")
    if args.cpu_smoke:
        if args.run_spec or args.output_dir:
            parser.error("--cpu-smoke uses temporary inputs and takes no paths")
    elif args.run_spec is None or args.output_dir is None:
        parser.error("--run-spec and --output-dir are required")
    elif not args.run_spec.is_absolute() or not args.output_dir.is_absolute():
        parser.error("--run-spec and --output-dir must be absolute paths")
    return args


def main() -> int:
    args = _parse_args()
    if args.cpu_smoke:
        result = _cpu_smoke()
        print(json.dumps(result, sort_keys=True))
        return 0
    runs = _load_run_specs(args.run_spec)
    output = args.output_dir.resolve()
    if output.exists():
        raise ValueError(f"output directory already exists: {output}")
    output.mkdir(parents=True)
    outputs = _run_commands(runs, output, args.minimum_updates)
    result = _compare(outputs, minimum_updates=args.minimum_updates)
    for run in outputs:
        run["updates_sha256"] = _sha256(cast(Path, run["updates_path"]))
        run["logger_events_sha256"] = _sha256(cast(Path, run["events_path"]))
        run["updates_path"] = (
            cast(Path, run["updates_path"]).relative_to(output).as_posix()
        )
        run["events_path"] = (
            cast(Path, run["events_path"]).relative_to(output).as_posix()
        )
    result["runs"] = outputs
    result["source_commit"] = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    result["run_kind"] = "production"
    result["gate_eligible"] = True
    result_path = output / "result.json"
    result_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(result_path.as_posix())
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
