"""Compare the training losses of the real training commands on RICO25.

``run`` starts one training command, of the original or of this package, and records
the loss, learning rate and batch of 1,501 optimizer updates. Each system initializes
its own weights. ``compare`` joins the runs of three seeds and applies the loss rule of
``docs/training-reproduction.md``.

Only shipped commands can pass: a run with ``--package-argument`` is for diagnosis. Its
comparison is always ``INVALID``, and ``loss_rule_alone`` shows what the loss rule says
about it.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any  # noqa: TID251 -- JSON records

import torch

from training_entry_points import (
    Recorder,
    install_hooks,
    model_problems,
    original_command,
    package_command,
    provenance,
    run_command,
    sha256_tensors,
)

MINIMUM_UPDATES = 1500
# The original logs after update 1 and then every 50 updates, so 1,501 is its first
# log that covers at least 1,500 updates.
LOG_INTERVAL = 50
UPDATES = MINIMUM_UPDATES + 1
SEEDS = (102, 103, 104)
LEARNING_RATE = 4e-5
ANNEAL_STEPS = 175_000
Run = dict[str, Any]


def run(args: argparse.Namespace) -> None:
    """Run one training command and write its records."""
    output = args.output.resolve()
    output.mkdir(parents=True)
    install_hooks()
    sources = provenance()
    first_weights: list[str] = []

    def before_losses(recorder: Recorder) -> None:
        if not first_weights and recorder.model is not None:
            first_weights.append(sha256_tensors(*recorder.model.parameters()))

    with (output / "updates.jsonl").open("x") as stream:

        def on_update(recorder: Recorder) -> None:
            row = {
                "update": recorder.update,
                "objective": recorder.objectives[0],
                "learning_rate": recorder.learning_rate,
                "batch_sha256": sha256_tensors(recorder.tokens.to(torch.uint8)),
            }
            print(json.dumps(row), file=stream, flush=True)

        recorder = Recorder(args.system, args.updates, on_update, before_losses)
        command = (
            original_command(args.seed, output)
            if args.system == "original"
            else package_command(args.seed, output, args.package_argument)
        )
        run_command(recorder, command, output)

    meta = {
        "system": args.system,
        "seed": args.seed,
        "command": command,
        "first_weights_sha256": first_weights[0],
        "model_source_problems": model_problems(args.system, recorder.model_source),
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "provenance": sources,
    }
    (output / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")


def load_run(directory: Path) -> Run:
    """Read one recorded run and, for the original, the values its logger wrote."""
    result: Run = json.loads((directory / "meta.json").read_text())
    lines = (directory / "updates.jsonl").read_text().splitlines()
    result["updates"] = [json.loads(line) for line in lines]
    log = directory / "logger" / "progress.csv"
    if log.exists():
        with log.open(newline="") as stream:
            # Rows without a step come from the validation of the original.
            result["logged"] = {
                int(row["step"]) + 1: float(row["eval_loss"])
                for row in csv.DictReader(stream)
                if row["step"]
            }

    return result


def smoothed(updates: Sequence[Mapping[str, Any]]) -> dict[int, float]:
    """Average the losses since the previous log, exactly as the original logger does."""
    values: dict[int, float] = {}
    mean, count = 0.0, 0
    for row in updates:
        mean = mean * count / (count + 1) + row["objective"] / (count + 1)
        count += 1
        if (row["update"] - 1) % LOG_INTERVAL == 0:
            values[row["update"]] = mean
            mean, count = 0.0, 0

    return values


def run_problems(run_: Run, system: str) -> list[str]:
    """Return why a recorded run is not usable evidence."""
    label = f"{system} seed {run_['seed']}"
    updates = run_["updates"]
    problems = [f"{label}: {text}" for text in run_["model_source_problems"]]
    if run_["system"] != system:
        problems.append(f"{label}: this is a run of the {run_['system']}")

    # Earlier versions could feed the package the batches of an original run.
    if run_.get("batches", "own loader") != "own loader":
        problems.append(f"{label}: the batches come from another run")

    extra = run_["command"][len(package_command(0, Path())) :]
    if system == "package" and extra:
        problems.append(f"{label}: this is not the shipped command: {extra}")

    if len(updates) <= MINIMUM_UPDATES or [row["update"] for row in updates] != list(
        range(1, len(updates) + 1)
    ):
        problems.append(f"{label}: updates are missing")

    if not all(math.isfinite(row["objective"]) for row in updates):
        problems.append(f"{label}: a loss is not finite")

    if system == "original" and run_.get("logged") != smoothed(updates):
        problems.append(f"{label}: the recorded losses are not the logged losses")

    return problems


def _source_problem(originals: Sequence[Run], packages: Sequence[Run]) -> str:
    """Compare the sources of the runs.

    The package and the runners cannot change a finished original run. It therefore
    stays valid when only they change. All values of both systems are in the result.
    """
    for runs in (originals, packages):
        sources = [
            {k: v for k, v in run_["provenance"].items() if k != "source_commit"}
            for run_ in runs
        ]
        if any(source != sources[0] for source in sources):
            return "the runs of one system do not share all sources"

    shared = ("original_sha256", "original_data_sha256", "torch", "gpu")
    original, package = (runs[0]["provenance"] for runs in (originals, packages))
    if any(original[key] != package[key] for key in shared):
        return "the systems do not share the original source, data, torch and GPU model"

    return ""


def compare(originals: Sequence[Run], packages: Sequence[Run]) -> dict[str, Any]:
    """Apply the loss rule to matched runs of both systems."""
    problems = [
        text
        for system, runs in (("original", originals), ("package", packages))
        for run_ in runs
        for text in run_problems(run_, system)
    ]
    seeds = [run_["seed"] for run_ in originals]
    if len(set(seeds)) < len(SEEDS) or seeds != [run_["seed"] for run_ in packages]:
        problems.append("the two systems need the same three or more seeds")

    if len({len(run_["updates"]) for run_ in (*originals, *packages)}) > 1:
        problems.append("the runs do not have the same number of updates")

    if message := _source_problem(originals, packages):
        problems.append(message)

    streams = []
    for original, package in zip(originals, packages, strict=False):
        first = next(
            (
                a["update"]
                for a, b in zip(original["updates"], package["updates"], strict=False)
                if a["batch_sha256"] != b["batch_sha256"]
            ),
            None,
        )
        streams.append(first)
        if first is not None:
            problems.append(
                f"seed {original['seed']}: batches differ from update {first}"
            )

    medians = {
        system: [statistics.median(smoothed(run_["updates"]).values()) for run_ in runs]
        for system, runs in (("original", originals), ("package", packages))
    }
    low, high = min(medians["original"]), max(medians["original"])
    width = high - low
    summary = statistics.median(medians["package"])
    inside = low - width <= summary <= high + width
    decision = "PASS" if inside else "FAIL"
    return {
        "status": "INVALID" if problems else decision,
        "loss_rule_alone": decision,
        "problems": problems,
        "objective": "loss tensor whose backward pass feeds each AdamW step",
        "smoothing": "mean over the updates since the previous log",
        "log_updates": list(smoothed(originals[0]["updates"])),
        "seeds": seeds,
        "provenance": {
            system: runs[0]["provenance"]
            for system, runs in (("original", originals), ("package", packages))
        },
        "original_medians": medians["original"],
        "package_medians": medians["package"],
        "package_summary": summary,
        "original_range": [low, high],
        "accepted_range": [low - width, high + width],
        "first_different_batch": streams,
        "same_first_weights": [
            a["first_weights_sha256"] == b["first_weights_sha256"]
            for a, b in zip(originals, packages, strict=False)
        ],
        "largest_learning_rate_error": max(
            abs(
                row["learning_rate"]
                - LEARNING_RATE * (1 - (row["update"] - 1) / ANNEAL_STEPS)
            )
            for run_ in (*originals, *packages)
            for row in run_["updates"]
        ),
    }


def main() -> None:
    """Run one training command, or compare recorded runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    single = commands.add_parser("run")
    single.add_argument("--system", choices=["original", "package"], required=True)
    single.add_argument("--seed", type=int, required=True)
    single.add_argument("--output", type=Path, required=True)
    single.add_argument("--updates", type=int, default=UPDATES)
    single.add_argument("--package-argument", action="append", default=[])
    join = commands.add_parser("compare")
    join.add_argument("--originals", type=Path, nargs="+", required=True)
    join.add_argument("--packages", type=Path, nargs="+", required=True)
    join.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        run(args)
        return

    result = compare(
        [load_run(path) for path in args.originals],
        [load_run(path) for path in args.packages],
    )
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    raise SystemExit(result["status"] != "PASS")


if __name__ == "__main__":
    main()
