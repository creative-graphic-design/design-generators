"""Check that objective tracing leaves tiny CPU training runs unchanged."""

from __future__ import annotations

import copy
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import pytest
import torch
from lightning.pytorch import Callback, LightningModule, Trainer
from lightning.pytorch.loggers import CSVLogger
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

import run_cgl_label_loss_envelope as collector
from ralf_objective_trace_adapter import (
    RalfObjectiveTraceCallback,
    TraceFiles,
    _TraceComplete,
    _observe_training,
    _observe_writer,
)

ROOT = Path(__file__).resolve().parents[4]


class Tiny(LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(2, 1)
        self.losses: list[float] = []

    def training_step(self, batch: Mapping[str, object], batch_idx: int) -> Tensor:
        del batch_idx
        x, y = batch["features"], batch["targets"]
        assert isinstance(x, Tensor) and isinstance(y, Tensor)
        loss = (self.linear(x) - y).square().mean()
        self.losses.append(float(loss.detach()))
        self.log("train_loss", loss, on_step=True, on_epoch=True)
        return loss

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.1)


class OriginalTiny(nn.Linear):
    def preprocess(self, inputs: Mapping[str, object]) -> Mapping[str, object]:
        return inputs


def _data() -> DataLoader[dict[str, object]]:
    x = torch.arange(8, dtype=torch.float32).reshape(4, 2) / 10
    y = torch.arange(4, dtype=torch.float32).reshape(4, 1) / 10
    rows: list[dict[str, object]] = [
        {"features": a, "targets": b, "sample_ids": str(i)}
        for i, (a, b) in enumerate(zip(x, y, strict=True))
    ]
    return DataLoader(cast(Dataset[dict[str, object]], rows), batch_size=2)


def _fit(m: Tiny, p: Path, cb: Callback | None, epochs: int = 2) -> Trainer:
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=epochs,
        logger=CSVLogger(str(p), name="logs"),
        callbacks=[] if cb is None else [cb],
        enable_checkpointing=False,
    )
    trainer.fit(m, train_dataloaders=_data())
    return trainer


@pytest.fixture
def run_spec_template() -> list[dict[str, object]]:
    path = Path(__file__).with_name("ralf_objective_trace_run_spec.json")
    return collector._load_run_specs(path)


def test_committed_run_spec_is_collector_valid() -> None:
    path = Path(__file__).with_name("ralf_objective_trace_run_spec.json")
    runs = collector._load_run_specs(path)

    assert len(runs) == 6
    assert {(run["system"], run["seed"]) for run in runs} == {
        (system, seed) for system in ("original", "package") for seed in (1, 2, 3)
    }
    assert all(
        run["cwd"] == str(ROOT) and Path(cast(str, run["cwd"])).is_absolute()
        for run in runs
    )


@pytest.mark.vendor_parity
def test_original_run_spec_command_composes_vendor_hydra_config(
    run_spec_template: list[dict[str, object]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_run = next(
        run
        for run in run_spec_template
        if run["system"] == "original" and run["seed"] == 1
    )
    command = cast(list[str], original_run["command"])
    overrides = command[command.index("original") + 1 :]
    config_dir = ROOT / "vendor" / "ralf" / "image2layout" / "train" / "config"
    monkeypatch.syspath_prepend(str(ROOT / "vendor" / "ralf"))
    from hydra import compose, initialize_config_dir

    from image2layout.train.config import init_train_config_store

    init_train_config_store()

    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        config = compose(
            config_name="main", overrides=overrides, return_hydra_config=True
        )

    assert config.generator._target_ == (
        "image2layout.train.models.generator."
        "ConcateAuxilaryTaskConcateCrossAttnRetrievalAugmentedAutoreg"
    )
    assert config.hydra.runtime.choices.experiment == "ralf"


# fmt: off
def _parse(
    updates: Path, events: Path, system: str = "original", seed: int = 1
) -> list[Mapping[str, object]]:
    metadata, rows = collector._updates(collector._json_rows(updates), system=system, seed=seed, minimum_updates=1)
    return collector._events(collector._json_rows(events)[1:], metadata=metadata, update_count=len(rows), system=system, seed=seed)


def _step(model: OriginalTiny, optimizer: torch.optim.Optimizer, batch: Mapping[str, object]) -> float:
    prepared = model.preprocess(batch)
    loss = (model(prepared["x"]) - prepared["y"]).square().mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return float(loss.detach())
# fmt: on


def test_trace_is_observational_and_collector_compatible(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    run_spec_template: list[dict[str, object]],
) -> None:
    assert {
        (r["system"], r["seed"]) for r in collector._validate_specs(run_spec_template)
    } == {(system, seed) for system in ("original", "package") for seed in (1, 2, 3)}
    config = tmp_path / "config.yaml"
    config.write_text("tiny: true\n", encoding="utf-8")
    updates, events = tmp_path / "updates.jsonl", tmp_path / "events.jsonl"
    monkeypatch.setenv("RALF_OBJECTIVE_UPDATES_PATH", str(updates))
    monkeypatch.setenv("RALF_OBJECTIVE_LOGGER_EVENTS_PATH", str(events))
    monkeypatch.setenv("RALF_OBJECTIVE_SEED", "7")
    monkeypatch.setenv("RALF_OBJECTIVE_MINIMUM_UPDATES", "3")
    monkeypatch.setattr(sys, "argv", ["traingen", "fit", "--config", str(config)])
    torch.manual_seed(22)
    baseline, traced = Tiny(), Tiny()
    traced.load_state_dict(copy.deepcopy(baseline.state_dict()))
    _fit(baseline, tmp_path / "base", None)
    trainer = _fit(traced, tmp_path / "trace", RalfObjectiveTraceCallback(), 5)
    assert trainer.current_epoch == 2 and trainer.global_step == 4
    assert traced.losses == baseline.losses
    for name, value in traced.state_dict().items():
        torch.testing.assert_close(value, baseline.state_dict()[name], rtol=0, atol=0)
    package_events = _parse(updates, events, "package", 7)
    assert [(e["start_update"], e["end_update"]) for e in package_events] == [
        (1, 2),
        (3, 4),
    ]

    monkeypatch.setenv("RALF_OBJECTIVE_SEED", "1")
    torch.manual_seed(8)
    baseline, traced = OriginalTiny(2, 1), OriginalTiny(2, 1)
    traced.load_state_dict(copy.deepcopy(baseline.state_dict()))
    baseline_opt, traced_opt = (
        torch.optim.SGD(baseline.parameters(), lr=0.1),
        torch.optim.SGD(traced.parameters(), lr=0.1),
    )
    trace, writer = TraceFiles("original", 1, b"tiny config"), Mock()
    restore = _observe_training({"gen": traced}, {"gen": traced_opt}, trace)
    try:
        batch = {
            "id": ["sample"],
            "x": torch.tensor([[0.2, 0.3]]),
            "y": torch.tensor([[0.1]]),
        }
        _observe_writer(writer, trace)
        baseline_losses = [_step(baseline, baseline_opt, batch) for _ in range(3)]
        traced_losses = []
        with pytest.raises(_TraceComplete):
            for step in range(4):
                loss = _step(traced, traced_opt, batch)
                traced_losses.append(loss)
                writer.add_scalar("train_on_epoch/G/total", loss, step + 1)
        assert traced_losses == baseline_losses
        assert all(
            torch.equal(value, traced.state_dict()[name])
            for name, value in baseline.state_dict().items()
        )
    finally:
        restore()
        trace.close()
    parsed_events = _parse(updates, events)
    assert len(parsed_events) == writer.add_scalar.call_count == 3
    assert cast(int, parsed_events[-1]["end_update"]) >= 3
