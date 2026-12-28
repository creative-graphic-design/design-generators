"""Train the original and the package side by side for 300 updates on RICO25.

``run`` starts the real training commands of both systems in one process and lets them
take turns, one update each. Every package run starts from the original's first weights.
Noise members are further package runs whose weights are first moved by one float32 step.
One GPU cannot hold all nineteen members, so several ``run`` calls share them, and each
call repeats the original and the unchanged package run. ``score`` joins the calls and
applies the rule of ``docs/training-reproduction.md``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import threading
import time
import traceback
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import IO, Any  # noqa: TID251 -- JSON records

import torch
from layout_diffusion.conversion import remap_transformer_state_dict
from traingen_parity.lockstep import evaluate_lockstep
from traingen_parity.perturbation import perturb_float32_parameters_

from training_entry_points import (
    Recorder,
    assert_tf32_disabled,
    install_hooks,
    model_problems,
    original_command,
    package_command,
    provenance,
    run_command,
    sha256_tensors,
)

UPDATES = 300
MEMBERS = tuple(range(1, 20))
BATCH_SIZE = 64
EXCEEDANCE = 1e-3
STREAMS = ("batch_sha256", "inputs_sha256", "draws_sha256", "learning_rate")
Row = dict[str, Any]


def _parameters(recorder: Recorder) -> dict[str, torch.Tensor]:
    if recorder.model is None:
        raise RuntimeError("the run has no model yet")

    return {
        name: value.detach()
        for name, value in remap_transformer_state_dict(
            dict(recorder.model.named_parameters())
        ).items()
    }


def _one_step_apart(before: torch.Tensor, after: torch.Tensor) -> bool:
    up = torch.nextafter(before, torch.full_like(before, torch.inf))
    down = torch.nextafter(before, torch.full_like(before, -torch.inf))
    return bool(((after == up) | (after == down)).all())


class Lockstep:
    """Let several training commands take turns and compare them after each round."""

    def __init__(
        self,
        output: Path,
        members: Sequence[int],
        *,
        seed: int,
        updates: int,
        package_arguments: Sequence[str],
    ) -> None:
        """Prepare one recorder per trajectory."""
        self.output = output
        self.seed = seed
        self.package_arguments = tuple(package_arguments)
        self.members = tuple(members)
        self.names = ("original", "package", *(f"noise-{k:02d}" for k in members))
        self.systems = ("original", *("package" for _ in self.names[1:]))
        self.recorders = [
            Recorder(
                system,
                updates,
                on_update=self._finish_update,
                before_losses=self._before_losses,
                record_draws=True,
            )
            for system in self.systems
        ]
        self.rows: list[Row] = [{} for _ in self.names]
        self.commands: dict[str, list[str]] = {}
        self.receipts: dict[str, Any] = {}
        self.first_weights: dict[str, torch.Tensor] = {}
        self.files: dict[str, IO[str]] = {}
        self.provenance = provenance()
        self.turn = 0
        self.error = ""
        self.condition = threading.Condition()

    def _wait(self, index: int) -> None:
        with self.condition:
            self.condition.wait_for(lambda: self.turn == index or self.error)
            if self.error:
                raise RuntimeError("another trajectory stopped")

    def _pass_on(self, index: int) -> None:
        with self.condition:
            self.turn = (index + 1) % len(self.names)
            self.condition.notify_all()

    def _before_losses(self, recorder: Recorder) -> None:
        index = self.recorders.index(recorder)
        if not recorder.started:
            recorder.started = True
            self._start(index, recorder)

        torch.manual_seed(1_000_000 + 1_000 * self.seed + recorder.update + 1)

    def _start(self, index: int, recorder: Recorder) -> None:
        model = recorder.model
        if model is None:
            raise RuntimeError("the run has no model yet")

        name = self.names[index]
        own = sha256_tensors(*_parameters(recorder).values())
        if index == 0:
            self.first_weights = {
                k: v.clone() for k, v in _parameters(recorder).items()
            }
        else:
            model.load_state_dict(self.first_weights, strict=True)

        receipt: dict[str, Any] = {
            "own_first_weights_sha256": own,
            "tf32": assert_tf32_disabled(),
            "model_source_problems": model_problems(
                self.systems[index], recorder.model_source
            ),
        }
        if index > 1:
            member = self.members[index - 2]
            receipt |= dataclasses.asdict(
                perturb_float32_parameters_(model, member_id=member)
            )
            receipt["one_step_apart"] = all(
                _one_step_apart(self.first_weights[key], value)
                for key, value in _parameters(recorder).items()
            )

        receipt["first_weights_sha256"] = sha256_tensors(
            *_parameters(recorder).values()
        )
        self.receipts[name] = receipt

    def _finish_update(self, recorder: Recorder) -> None:
        index = self.recorders.index(recorder)
        gradients = [
            parameter.grad.detach().square().sum()
            for parameter in (recorder.model or torch.nn.Module()).parameters()
            if parameter.grad is not None
        ]
        self.rows[index] = {
            "loss": recorder.objectives[0],
            "gradient_norm": float(torch.stack(gradients).sum().sqrt()),
            "learning_rate": recorder.learning_rate,
            "batch_sha256": sha256_tensors(recorder.tokens.long()),
            "inputs_sha256": recorder.inputs_sha256,
            "draws_sha256": sha256_tensors(
                torch.tensor(list("".join(recorder.draws).encode()), dtype=torch.uint8)
            ),
            "dropout_calls": sum(draw.startswith("dropout") for draw in recorder.draws),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
        }
        if index == len(self.names) - 1:
            self._write(recorder.update)

        self._pass_on(index)
        self._wait(index)

    def _write(self, update: int) -> None:
        parameters = [_parameters(recorder) for recorder in self.recorders]
        for index in range(1, len(self.names)):
            base = 0 if index == 1 else 1
            keys = list(parameters[base])
            differences = torch.stack(
                [
                    (parameters[index][key] - parameters[base][key]).abs().max()
                    for key in keys
                ]
            )
            largest = int(differences.argmax())
            pair = (self.rows[base], self.rows[index])
            row: Row = {
                "update": update,
                **{key: [side[key] for side in pair] for key in self.rows[base]},
                "max_parameter_difference": float(differences[largest]),
                "largest_difference_state": keys[largest],
                "sampler_state": {"seed": self.seed, "cursor": update * BATCH_SIZE},
                "source_commit": self.provenance["source_commit"],
                "original_sha256": self.provenance["original_sha256"],
            }
            name = "cross" if index == 1 else self.names[index]
            if name not in self.files:
                self.files[name] = (self.output / f"{name}.jsonl").open("x")

            print(json.dumps(row, sort_keys=True), file=self.files[name], flush=True)
            if problems := row_problems(row, update):
                raise RuntimeError(f"{name}: {'; '.join(problems)}")

    def _trajectory(self, index: int) -> None:
        name, recorder = self.names[index], self.recorders[index]
        directory = self.output / name
        try:
            self._wait(index)
            directory.mkdir()
            command = (
                original_command(self.seed, directory)
                if recorder.system == "original"
                else package_command(self.seed, directory, self.package_arguments)
            )
            self.commands[name] = command
            run_command(recorder, command, directory)
            self._pass_on(index)
        except Exception:
            with self.condition:
                self.error = self.error or f"{name}: {traceback.format_exc()}"
                self.condition.notify_all()

    def run(self) -> None:
        """Run all trajectories and write the receipts, also after a failure."""
        begin = time.monotonic()
        threads = [
            threading.Thread(target=self._trajectory, args=(index,))
            for index in range(len(self.names))
        ]
        for thread in threads:
            thread.start()

        for thread in threads:
            thread.join()

        payload = {
            "provenance": self.provenance,
            "commands": self.commands,
            "package_arguments": self.package_arguments,
            "seed": self.seed,
            "members": self.members,
            "receipts": self.receipts,
            "error": self.error,
            "seconds": round(time.monotonic() - begin),
        }
        (self.output / "receipts.json").write_text(json.dumps(payload, indent=1) + "\n")
        if self.error:
            raise SystemExit(self.error)


def row_problems(row: Row, update: int) -> list[str]:
    """Return why one recorded update cannot be compared."""
    problems = [
        f"{key} differs at update {update}"
        for key in STREAMS
        if row[key][0] != row[key][1]
    ]
    if row["update"] != update:
        problems.append(f"update {row['update']} stands in place of {update}")

    if not all(row["dropout_calls"]):
        problems.append(f"no dropout at update {update}")

    if not all(row["deterministic"]):
        problems.append(f"kernels not deterministic at update {update}")

    return problems


def shard_problems(shards: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return why the runs of all shards are not one valid ensemble."""
    problems = [
        f"a run stopped: {shard['error'][:200]}" for shard in shards if shard["error"]
    ]
    for key in ("provenance", "package_arguments", "seed"):
        if any(shard[key] != shards[0][key] for shard in shards):
            problems.append(f"{key} differs between runs")

    if arguments := shards[0]["package_arguments"]:
        problems.append(f"this is not the shipped command: {arguments}")

    for name in ("original", "package"):
        if (
            len({shard["receipts"][name]["first_weights_sha256"] for shard in shards})
            != 1
        ):
            problems.append(f"first weights of {name} differ between runs")

    for shard in shards:
        receipts = shard["receipts"]
        if (
            receipts["package"]["first_weights_sha256"]
            != receipts["original"]["first_weights_sha256"]
        ):
            problems.append("the package did not start from the original's weights")

        for name, value in receipts.items():
            problems += [f"{name}: {text}" for text in value["model_source_problems"]]
            if not value.get("one_step_apart", True):
                problems.append(f"{name} is not one float32 step away")

    noise = [
        value["after_sha256"]
        for shard in shards
        for name, value in shard["receipts"].items()
        if name.startswith("noise")
    ]
    if len(set(noise)) != len(noise):
        problems.append("two noise members have the same weights")

    return problems


def score(
    shards: Sequence[Mapping[str, Any]], traces: Sequence[Mapping[str, list[Row]]]
) -> dict[str, Any]:
    """Apply the shared rule and the checks that make its result valid."""
    problems = shard_problems(shards)
    cross = traces[0]["cross"]
    if any(trace["cross"] != cross for trace in traces):
        problems.append("the repeated original and package runs are not identical")

    noise = {
        int(name.removeprefix("noise-")): rows
        for trace in traces
        for name, rows in trace.items()
        if name != "cross"
    }
    if sum(len(trace) - 1 for trace in traces) != len(noise):
        problems.append("a noise member appears twice")

    package_losses = [row["loss"][1] for row in cross]
    for name, rows in (("cross", cross), *noise.items()):
        problems += [
            f"{name}: {text}"
            for number, row in enumerate(rows, 1)
            for text in row_problems(row, number)
        ]
        if name != "cross" and [row["loss"][0] for row in rows] != package_losses:
            problems.append(f"member {name} was not compared with the package run")

    result = evaluate_lockstep(
        [(row["update"], *row["loss"]) for row in cross],
        [
            (k, [(row["update"], *row["loss"]) for row in noise[k]])
            for k in sorted(noise)
        ],
    )
    return {
        "status": "INVALID" if problems else result.status,
        "problems": problems[:20],
        "rule": dataclasses.asdict(result),
        "first_exceedance": {
            str(name): next(
                (
                    {
                        "update": row["update"],
                        "state": row["largest_difference_state"],
                        "difference": row["max_parameter_difference"],
                    }
                    for row in rows
                    if abs(row["loss"][1] - row["loss"][0])
                    > EXCEEDANCE * abs(row["loss"][0])
                ),
                None,
            )
            for name, rows in (("cross", cross), *sorted(noise.items()))
        },
    }


def load_shard(directory: Path) -> tuple[dict[str, Any], dict[str, list[Row]]]:
    """Read the receipts and traces of one ``run`` call."""
    traces = {
        path.stem: [json.loads(line) for line in path.read_text().splitlines()]
        for path in sorted(directory.glob("*.jsonl"))
    }
    return json.loads((directory / "receipts.json").read_text()), traces


def main() -> None:
    """Run one part of the probe, or score all parts."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--members", type=int, nargs="*", default=[], choices=MEMBERS)
    run.add_argument("--seed", type=int, default=102)
    run.add_argument("--updates", type=int, default=UPDATES)
    run.add_argument("--package-argument", action="append", default=[])
    join = commands.add_parser("score")
    join.add_argument("--output", type=Path, required=True)
    join.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "score":
        shards, traces = zip(*(load_shard(path) for path in args.runs), strict=True)
        result = score(shards, traces)
        args.output.write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps(result, indent=1))
        raise SystemExit(result["status"] != "PASS")

    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise SystemExit(
            "set CUBLAS_WORKSPACE_CONFIG=:4096:8 for deterministic kernels"
        )

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    assert_tf32_disabled()
    args.output.mkdir(parents=True)
    install_hooks()
    Lockstep(
        args.output.resolve(),
        args.members,
        seed=args.seed,
        updates=args.updates,
        package_arguments=args.package_argument,
    ).run()


if __name__ == "__main__":
    main()
