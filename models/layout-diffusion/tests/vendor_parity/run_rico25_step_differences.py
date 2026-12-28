"""Record every difference between the original and the package, update by update.

``run`` uses the real training commands and the turns of ``run_rico25_300_lockstep.py``,
but compares more: single gradients, optimizer state and averaged weights. The two
systems are left alone after the shared start. With ``--synchronize``, the package takes
over the complete state of the original before every update, so that each update is
compared on its own. ``summarize`` applies the limits of the one-step test.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import torch
from layout_diffusion.training.lightning_module import LayoutDiffusionTrainingModule

from run_rico25_300_lockstep import UPDATES, Lockstep, Row, _parameters
from training_entry_points import Recorder, assert_tf32_disabled, install_hooks

Tensors = dict[str, torch.Tensor]
MOMENTS = ("exp_avg", "exp_avg_sq")
# The limits of the one-step and the repeated-step tests, as (relative, absolute).
LIMITS = {
    "loss": (2e-5, 2e-4),
    "gradient_norm": (5e-5, 2e-4),
    "weights": (1e-4, 3e-4),
    "averaged_weights": (1e-4, 3e-4),
}


@dataclass
class State:
    """The complete training state of one system between two updates."""

    weights: Tensors
    averaged: Tensors
    optimizer: dict[str, Tensors]


@dataclass
class Owners:
    """The training loop of the original and the training module of the package."""

    by_thread: dict[int, object] = field(default_factory=dict)

    def note(self, function: Callable[..., None]) -> Callable[..., None]:
        """Remember the object whose method runs in this thread."""

        @functools.wraps(function)
        def noted(owner: object, *args: object, **kwargs: object) -> None:
            self.by_thread[threading.get_ident()] = owner
            function(owner, *args, **kwargs)

        return noted


def largest(ours: Mapping[str, torch.Tensor], base: Mapping[str, torch.Tensor]) -> Row:
    """Return the largest difference, its tensor and the relative size of all."""
    names = list(base)
    differences = [ours[name].double() - base[name].double() for name in names]
    maxima = torch.stack([value.abs().max() for value in differences])
    squares = torch.stack([value.square().sum() for value in differences]).sum()
    size = torch.stack([base[name].double().square().sum() for name in names]).sum()
    index = int(maxima.argmax())
    return {
        "largest": float(maxima[index]),
        "tensor": names[index],
        "relative": float((squares / size).sqrt()) if size else float(squares.sqrt()),
    }


def outside(ours: Tensors, base: Tensors, limit: tuple[float, float]) -> dict[str, int]:
    """Count the values of each tensor that differ by more than the limit."""
    relative, absolute = limit
    counts = {
        k: int((~torch.isclose(ours[k], base[k], rtol=relative, atol=absolute)).sum())
        for k in base
    }
    return {name: count for name, count in counts.items() if count}


class StepDifferences(Lockstep):
    """Compare the complete state of both systems after every update."""

    def __init__(
        self,
        output: Path,
        *,
        seed: int,
        updates: int,
        synchronize: bool,
        package_arguments: Sequence[str],
        owners: Owners,
    ) -> None:
        """Prepare one original and one package run."""
        super().__init__(
            output,
            (),
            seed=seed,
            updates=updates,
            package_arguments=package_arguments,
        )
        self.synchronize = synchronize
        self.owners = owners
        self.before: dict[int, State] = {}
        self.optimizers: dict[int, torch.optim.Optimizer] = {}
        self.averaged: Row = {}

    def _state(self, index: int) -> State:
        owner = self.owners.by_thread[threading.get_ident()]
        recorder = self.recorders[index]
        if recorder.system == "original":
            averaged = list(getattr(owner, "ema_params")[0])
            self.optimizers[index] = getattr(owner, "opt")
        else:
            module = cast(LayoutDiffusionTrainingModule, owner)
            averaged = list(module._ema_params.values())
            self.optimizers[index] = module.trainer.optimizers[0]

        weights = _parameters(recorder)
        device = next(iter(weights.values())).device
        return State(
            {name: value.clone() for name, value in weights.items()},
            {
                name: value.detach().to(device).clone()
                for name, value in zip(weights, averaged, strict=True)
            },
            self._optimizer_state(index),
        )

    def _optimizer_state(self, index: int) -> dict[str, Tensors]:
        parameters = (self.recorders[index].model or torch.nn.Module()).parameters()
        state = self.optimizers[index].state
        return {
            name: {key: value.clone() for key, value in state[parameter].items()}
            for name, parameter in zip(
                _parameters(self.recorders[index]), parameters, strict=True
            )
            if parameter in state
        }

    def _take_over(self, source: State) -> None:
        """Give the package copies of the original's weights, averages and optimizer."""
        module = cast(
            LayoutDiffusionTrainingModule,
            self.owners.by_thread[threading.get_ident()],
        )
        optimizer = module.trainer.optimizers[0]
        with torch.no_grad():
            for name, parameter in module.model.named_parameters():
                parameter.copy_(source.weights[name])
                module._ema_params[name] = source.averaged[name].clone()
                if name in source.optimizer:
                    copies = {k: v.clone() for k, v in source.optimizer[name].items()}
                    assert all(
                        copies[key].data_ptr() != value.data_ptr()
                        for key, value in source.optimizer[name].items()
                    )
                    optimizer.state[parameter] = copies

    def _before_losses(self, recorder: Recorder) -> None:
        super()._before_losses(recorder)
        index = self.recorders.index(recorder)
        state = self._state(index)
        if index == 1:
            base = self.before[0]
            if recorder.update:
                # The averages change after the optimizer step, so they are read here.
                self.averaged = largest(state.averaged, base.averaged) | {
                    "after_update": recorder.update,
                    "outside": outside(
                        state.averaged, base.averaged, LIMITS["averaged_weights"]
                    ),
                }

            if self.synchronize or not recorder.update:
                self._take_over(base)
                state = self._state(index)

        self.before[index] = state

    def _write(self, update: int) -> None:
        super()._write(update)
        base, ours = (_parameters(recorder) for recorder in self.recorders)
        gradients = [
            {
                name: cast(torch.Tensor, parameter.grad)
                for name, parameter in zip(
                    _parameters(recorder),
                    (recorder.model or torch.nn.Module()).parameters(),
                    strict=True,
                )
            }
            for recorder in self.recorders
        ]
        steps = [
            {name: after[name] - self.before[index].weights[name] for name in after}
            for index, after in enumerate((base, ours))
        ]
        optimizers = [self._optimizer_state(index) for index in (0, 1)]
        moments = {
            key: largest(
                *(
                    {name: value[key] for name, value in optimizers[index].items()}
                    for index in (1, 0)
                )
            )
            for key in MOMENTS
        }
        record: Row = {
            "update": update,
            "loss": [row["loss"] for row in self.rows],
            "gradient_norm": [row["gradient_norm"] for row in self.rows],
            "learning_rate": [row["learning_rate"] for row in self.rows],
            "gradients": largest(gradients[1], gradients[0]),
            "weights": largest(ours, base)
            | {"outside": outside(ours, base, LIMITS["weights"])},
            "weight_change": largest(steps[1], steps[0]),
            **moments,
            "optimizer_steps": [
                sorted({float(value["step"]) for value in state.values()})
                for state in optimizers
            ],
            "averaged_weights_before": self.averaged,
        }
        if "steps" not in self.files:
            self.files["steps"] = (self.output / "steps.jsonl").open("x")

        print(json.dumps(record, sort_keys=True), file=self.files["steps"], flush=True)


def exceeded(row: Row) -> list[str]:
    """Return which values of one update are outside the limits."""
    names = [
        name
        for name in ("loss", "gradient_norm")
        if abs(row[name][1] - row[name][0])
        > max(LIMITS[name][0] * abs(row[name][0]), LIMITS[name][1])
    ]
    if row["weights"]["outside"]:
        names.append("weights")

    if row["averaged_weights_before"].get("outside"):
        names.append("averaged_weights")

    if row["learning_rate"][0] != row["learning_rate"][1]:
        names.append("learning_rate")

    if row["optimizer_steps"][0] != row["optimizer_steps"][1]:
        names.append("optimizer_steps")

    return names


def summarize(directory: Path) -> Row:
    """Summarize one run and find its first difference."""
    rows = [json.loads(line) for line in (directory / "steps.jsonl").open()]
    if [row["update"] for row in rows] != list(range(1, len(rows) + 1)):
        raise SystemExit(f"{directory} does not hold every update once")

    receipts = json.loads((directory / "receipts.json").read_text())
    problems = {row["update"]: exceeded(row) for row in rows}
    first = {
        name: next((u for u, names in problems.items() if name in names), None)
        for name in (*LIMITS, "learning_rate", "optimizer_steps")
    }
    summary: Row = {
        "updates": len(rows),
        "error": receipts["error"],
        "source": receipts["provenance"],
        "first_update_outside_limit": first,
        "updates_outside_limit": sum(map(bool, problems.values())),
        "weights_outside_limit": {
            "most_values": max(sum(row["weights"]["outside"].values()) for row in rows),
            "tensors": sorted(
                {name for row in rows for name in row["weights"]["outside"]}
            ),
        },
        "first_unequal_loss": next(
            (row["update"] for row in rows if row["loss"][0] != row["loss"][1]), None
        ),
    }
    for name in ("loss", "gradient_norm"):
        values = [abs(b - a) / abs(a) for a, b in (row[name] for row in rows)]
        summary[name] = {
            "largest_relative": max(values),
            "update": values.index(max(values)) + 1,
        }

    for name in ("gradients", "weights", "weight_change", *MOMENTS):
        summary[name] = {
            key: max(row[name][key] for row in rows) for key in ("largest", "relative")
        }

    averages = [
        row["averaged_weights_before"]["largest"]
        for row in rows
        if row["averaged_weights_before"]
    ]
    summary["averaged_weights"] = {"largest": max(averages, default=None)}
    return summary


def main() -> None:
    """Run one comparison, or summarize finished ones."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--synchronize", action="store_true")
    run.add_argument("--seed", type=int, default=102)
    run.add_argument("--updates", type=int, default=UPDATES)
    run.add_argument("--package-argument", action="append", default=[])
    join = commands.add_parser("summarize")
    join.add_argument("runs", type=Path, nargs="+")
    join.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "summarize":
        summary = {path.name: summarize(path) for path in args.runs}
        args.output.write_text(json.dumps(summary, indent=1) + "\n")
        print(json.dumps(summary, indent=1))
        return

    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise SystemExit("set CUBLAS_WORKSPACE_CONFIG=:4096:8")

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    assert_tf32_disabled()
    args.output.mkdir(parents=True)
    install_hooks()
    from improved_diffusion.train_util import TrainLoop

    owners = Owners()
    for loop, name in (
        (TrainLoop, "run_loop"),
        (LayoutDiffusionTrainingModule, "on_fit_start"),
    ):
        setattr(loop, name, owners.note(getattr(loop, name)))

    StepDifferences(
        args.output.resolve(),
        seed=args.seed,
        updates=args.updates,
        synchronize=args.synchronize,
        package_arguments=args.package_argument,
        owners=owners,
    ).run()


if __name__ == "__main__":
    main()
