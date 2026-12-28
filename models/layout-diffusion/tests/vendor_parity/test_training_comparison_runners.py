"""Check that the two training comparisons reject faulty evidence."""

from __future__ import annotations

import copy
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any  # noqa: TID251 -- JSON records

import pytest
import torch

pytest.importorskip("lightning")

import training_entry_points
from run_rico25_300_lockstep import Row, score
from run_rico25_loss_comparison import Run, compare, smoothed
from run_rico25_step_differences import exceeded, largest, outside
from training_entry_points import Recorder, RunFinished

pytestmark = pytest.mark.training
Shards = list[dict[str, Any]]
Traces = list[dict[str, list[Row]]]


def _trace(offset: float) -> list[Row]:
    return [
        {
            "update": update,
            "loss": [100.0, 100.0 + offset],
            "batch_sha256": [f"b{update}"] * 2,
            "inputs_sha256": [f"i{update}"] * 2,
            "draws_sha256": [f"d{update}"] * 2,
            "learning_rate": [1.0, 1.0],
            "dropout_calls": [37, 37],
            "deterministic": [True, True],
            "largest_difference_state": "weight",
            "max_parameter_difference": 0.1,
        }
        for update in range(1, 301)
    ]


def _ensemble() -> tuple[Shards, Traces]:
    shards, traces = [], []
    for members in (range(1, 11), range(11, 20)):
        receipts: dict[str, dict[str, Any]] = {
            name: {"first_weights_sha256": "w", "model_source_problems": []}
            for name in ("original", "package")
        }
        trace = {"cross": _trace(0.5)}
        for member in members:
            receipts[f"noise-{member:02d}"] = {
                "first_weights_sha256": f"w{member}",
                "after_sha256": f"w{member}",
                "model_source_problems": [],
                "member_id": member,
                "one_step_apart": True,
            }
            noise = _trace(member / 10)
            for row in noise:
                row["loss"] = [100.5, 100.5 + member / 10]

            trace[f"noise-{member:02d}"] = noise

        shards.append(
            {
                "provenance": {"source_commit": "c"},
                "package_arguments": [],
                "seed": 102,
                "receipts": receipts,
                "error": "",
            }
        )
        traces.append(trace)

    return shards, traces


def test_lockstep_score_accepts_a_valid_ensemble() -> None:
    result = score(*_ensemble())
    assert (result["status"], result["problems"]) == ("PASS", [])


def test_lockstep_score_fails_when_the_systems_drift_apart() -> None:
    shards, traces = _ensemble()
    for trace in traces:
        for row in trace["cross"]:
            row["loss"][0] = 90.0

    result = score(shards, traces)
    assert (result["status"], result["problems"], result["rule"]["b"]) == (
        "FAIL",
        [],
        0,
    )


def _set(shard: int, name: str, key: str, value: object) -> Callable[..., None]:
    def change(shards: Shards, traces: Traces) -> None:
        del traces
        shards[shard]["receipts"][name][key] = value

    return change


def _set_row(name: str, key: str, value: object) -> Callable[..., None]:
    def change(shards: Shards, traces: Traces) -> None:
        del shards
        for trace in traces:
            if name in trace:
                trace[name][200][key] = value

    return change


def _drop_last_update(shards: Shards, traces: Traces) -> None:
    del shards
    traces[0]["noise-03"].pop()


def _drop_member(shards: Shards, traces: Traces) -> None:
    del shards
    del traces[1]["noise-19"]


def _change_repeat(shards: Shards, traces: Traces) -> None:
    del shards
    traces[1]["cross"][10]["loss"] = [100.0, 100.50001]


def _change_command(shards: Shards, traces: Traces) -> None:
    del traces
    for shard in shards:
        shard["package_arguments"] = ["--model.init_args.weight_decay=0.01"]


def _change_source(shards: Shards, traces: Traces) -> None:
    del traces
    shards[1]["provenance"] = {"source_commit": "other"}


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param(_set_row("cross", "batch_sha256", ["a", "b"]), id="other batch"),
        pytest.param(_set_row("cross", "inputs_sha256", ["a", "b"]), id="other noise"),
        pytest.param(_set_row("noise-04", "draws_sha256", ["a", "b"]), id="other mask"),
        pytest.param(_set_row("cross", "learning_rate", [1.0, 2.0]), id="other rate"),
        pytest.param(_set_row("cross", "dropout_calls", [0, 0]), id="no dropout"),
        pytest.param(_set_row("cross", "deterministic", [True, False]), id="kernels"),
        pytest.param(_set(1, "noise-15", "one_step_apart", False), id="large step"),
        pytest.param(_set(1, "noise-15", "after_sha256", "w14"), id="same member"),
        pytest.param(_set(0, "package", "first_weights_sha256", "x"), id="own weights"),
        pytest.param(
            _set(0, "original", "model_source_problems", ["package model"]),
            id="package compared with itself",
        ),
        pytest.param(_drop_last_update, id="missing update"),
        pytest.param(_drop_member, id="missing member"),
        pytest.param(_change_repeat, id="repeat differs"),
        pytest.param(_change_source, id="other source"),
        pytest.param(_change_command, id="other command"),
    ],
)
def test_lockstep_score_rejects_invalid_evidence(fault: Callable[..., None]) -> None:
    shards, traces = copy.deepcopy(_ensemble())
    fault(shards, traces)
    assert score(shards, traces)["status"] == "INVALID"


def _runs(system: str, level: float) -> list[Run]:
    runs = []
    for seed in (102, 103, 104):
        updates = [
            {
                "update": update,
                "objective": (level + seed / 10) * (1 + 1 / update),
                "learning_rate": 4e-5 * (1 - (update - 1) / 175_000),
                "batch_sha256": f"{seed}-{update}",
            }
            for update in range(1, 1502)
        ]
        run: Run = {
            "system": system,
            "seed": seed,
            "updates": updates,
            "command": training_entry_points.package_command(seed, Path("run")),
            "model_source_problems": [],
            "first_weights_sha256": f"w{seed}",
            "provenance": {
                "source_commit": system,
                "package_sha256": "p",
                "original_sha256": "o",
                "original_data_sha256": "d",
                "torch": "t",
                "gpu": "g",
            },
        }
        if system == "original":
            run["logged"] = smoothed(updates)

        runs.append(run)

    return runs


def test_loss_comparison_uses_the_original_log_updates() -> None:
    result = compare(_runs("original", 100.0), _runs("package", 100.0))
    assert (result["status"], result["problems"]) == ("PASS", [])
    assert result["log_updates"] == [1, *range(51, 1502, 50)]


def test_loss_comparison_fails_outside_the_accepted_range() -> None:
    result = compare(_runs("original", 100.0), _runs("package", 101.0))
    assert (result["status"], result["problems"]) == ("FAIL", [])


def test_loss_comparison_accepts_originals_from_before_a_package_change() -> None:
    originals, packages = _runs("original", 100.0), _runs("package", 100.0)
    for run in packages:
        run["provenance"]["package_sha256"] = "changed"

    assert compare(originals, packages)["status"] == "PASS"


def _shift_log(originals: list[Run], packages: list[Run]) -> None:
    del packages
    for row in originals[1]["updates"]:
        row["objective"] *= 1.0001


def _other_batch(originals: list[Run], packages: list[Run]) -> None:
    del originals
    packages[2]["updates"][494]["batch_sha256"] = "other"


def _short_run(originals: list[Run], packages: list[Run]) -> None:
    del originals
    packages[0]["updates"] = packages[0]["updates"][:1000]


def _longer_package_runs(originals: list[Run], packages: list[Run]) -> None:
    del originals
    for run in packages:
        last = run["updates"][-1]
        run["updates"] += [last | {"update": update} for update in range(1502, 3002)]


def _two_seeds(originals: list[Run], packages: list[Run]) -> None:
    originals.pop()
    packages.pop()


def _same_system(originals: list[Run], packages: list[Run]) -> None:
    packages[:] = copy.deepcopy(originals)


def _other_package_source(originals: list[Run], packages: list[Run]) -> None:
    del originals
    packages[1]["provenance"]["package_sha256"] = "other"


def _other_original_data(originals: list[Run], packages: list[Run]) -> None:
    del originals
    for run in packages:
        run["provenance"]["original_data_sha256"] = "other"


def _borrowed_batches(originals: list[Run], packages: list[Run]) -> None:
    del originals
    for run in packages:
        run["batches"] = "recorded original run"


def _other_command(originals: list[Run], packages: list[Run]) -> None:
    del originals
    for run in packages:
        run["command"].append("--model.init_args.learning_rate=0.00002")


@pytest.mark.parametrize(
    "fault",
    [
        _borrowed_batches,
        _other_command,
        _shift_log,
        _other_batch,
        _short_run,
        _longer_package_runs,
        _two_seeds,
        _same_system,
        _other_package_source,
        _other_original_data,
    ],
)
def test_loss_comparison_rejects_invalid_evidence(
    fault: Callable[[list[Run], list[Run]], None],
) -> None:
    originals, packages = _runs("original", 100.0), _runs("package", 100.0)
    fault(originals, packages)
    assert compare(originals, packages)["status"] == "INVALID"


def test_a_run_ends_before_the_next_update_and_not_inside_the_last_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The original writes its log between the last step and the next batch."""
    recorder = Recorder("original", 1, on_update=lambda recorder: None)
    monkeypatch.setitem(
        training_entry_points._RECORDERS, threading.get_ident(), recorder
    )
    model, tokens = torch.nn.Linear(1, 1), torch.zeros(1)
    recorder.losses_start(model, tokens)
    recorder.objectives = [1.0]
    training_entry_points._after_step(torch.optim.SGD(model.parameters()), (), {})
    assert recorder.update == 1
    with pytest.raises(RunFinished):
        recorder.losses_start(model, tokens)


@pytest.mark.parametrize(
    ("change", "name"),
    [
        ({}, None),
        ({"loss": [100.0, 100.01]}, "loss"),
        ({"gradient_norm": [100.0, 100.01]}, "gradient_norm"),
        ({"weights": {"outside": {"weight": 1}}}, "weights"),
        ({"averaged_weights_before": {"outside": {"weight": 1}}}, "averaged_weights"),
        ({"learning_rate": [1.0, 1.1]}, "learning_rate"),
        ({"optimizer_steps": [[1.0], [2.0]]}, "optimizer_steps"),
    ],
)
def test_step_differences_name_every_value_outside_its_limit(
    change: Row, name: str | None
) -> None:
    row: Row = {
        "loss": [100.0, 100.001],
        "gradient_norm": [100.0, 100.001],
        "weights": {"outside": {}},
        "averaged_weights_before": {},
        "learning_rate": [1.0, 1.0],
        "optimizer_steps": [[1.0], [1.0]],
    }
    assert exceeded(row | change) == ([name] if name else [])


def test_step_differences_find_the_changed_tensor() -> None:
    base = {"a": torch.ones(2), "b": torch.ones(2)}
    ours = {"a": torch.ones(2), "b": torch.tensor([1.0, 1.5])}
    assert outside(ours, base, (1e-4, 3e-4)) == {"b": 1}
    assert largest(ours, base) == {"largest": 0.5, "tensor": "b", "relative": 0.25}
