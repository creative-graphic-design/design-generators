"""Check the order of the training batches over several passes and restarts."""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

pytest.importorskip("lightning")

from layout_diffusion import LayoutDiffusionConfig
from layout_diffusion.training.datamodule import LayoutDiffusionDataModule
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.plugins.environments import LightningEnvironment

pytestmark = pytest.mark.training

BATCH_SIZE = 2
TRAIN_ROWS = 11  # five batches in a pass; the last row is left out
VALIDATION_ROWS = 5
VALIDATION_INTERVAL = 3
UPDATES = 23


class _Rows(Dataset[dict[str, torch.Tensor | str]]):
    def __init__(self, count: int) -> None:
        self.count = count

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        return {"input_ids": torch.tensor([index])}


class _DataModule(LayoutDiffusionDataModule):
    def setup(self, stage: str | None = None) -> None:
        del stage
        self.train_dataset = _Rows(TRAIN_ROWS)
        self.val_dataset = _Rows(VALIDATION_ROWS)


class _Recorder(LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.batches: list[list[int]] = []

    def training_step(
        self, batch: dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        del batch_idx
        self.batches.append(batch["input_ids"].flatten().tolist())
        torch.rand(3)  # a CPU training also draws from the global random state
        return self.weight.sum()

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        del batch, batch_idx
        torch.rand(1)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.1)


def _config() -> LayoutDiffusionConfig:
    return LayoutDiffusionConfig(
        dataset_name="publaynet", seq_length=19, max_num_elements=3, diffusion_steps=10
    )


def _data(*, workers: int = 0) -> _DataModule:
    return _DataModule(
        dataset_name="publaynet",
        config=_config(),
        batch_size=BATCH_SIZE,
        num_workers=workers,
        dataset_source="processed",
        preconsume_train_batches=1,
        processed_stream_rng_warmup=True,
    )


def _reference_order(seed: int) -> list[list[int]]:
    """Follow the original script: its loaders, draws and validation schedule."""

    def endless(rows: int) -> Iterator[dict[str, torch.Tensor]]:
        loader = DataLoader(
            _Rows(rows), batch_size=BATCH_SIZE, shuffle=True, drop_last=True
        )
        while True:
            yield from loader

    def embedding() -> torch.nn.Embedding:
        return torch.nn.Embedding(_config().vocab_size - 1, 8)

    torch.manual_seed(seed)
    torch.nn.init.normal_(embedding().weight)
    train, validation = endless(TRAIN_ROWS), endless(VALIDATION_ROWS)
    next(train)
    embedding()
    embedding()
    order = []
    for step in range(UPDATES):
        order.append(next(train)["input_ids"].flatten().tolist())
        if step % VALIDATION_INTERVAL == 0:
            next(validation)

    return order


@pytest.fixture(autouse=True)
def _short_validation_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "layout_diffusion.training.datamodule._REFERENCE_VALIDATION_INTERVAL",
        VALIDATION_INTERVAL,
    )


def _fit(
    output: Path,
    *,
    seed: int = 7,
    steps: int = UPDATES,
    workers: int = 0,
    limit_train_batches: int | None = None,
    validation_every: int | None = None,
    checkpoint: Path | None = None,
) -> list[list[int]]:
    module = _Recorder()
    torch.manual_seed(seed)
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=-1,
        max_steps=steps,
        limit_train_batches=limit_train_batches,
        val_check_interval=validation_every,
        num_sanity_val_steps=0,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[
            ModelCheckpoint(
                output, filename="{step}", every_n_train_steps=1, save_top_k=-1
            )
        ],
        plugins=[LightningEnvironment()],
    )
    trainer.fit(module, datamodule=_data(workers=workers), ckpt_path=checkpoint)
    return module.batches


def test_batches_follow_the_original_over_several_passes(tmp_path: Path) -> None:
    assert _fit(tmp_path) == _reference_order(7)


def test_worker_processes_do_not_change_the_batches(tmp_path: Path) -> None:
    assert _fit(tmp_path, workers=2) == _reference_order(7)


@pytest.mark.parametrize("limit", [1, 2, 5])
def test_short_epochs_continue_with_the_next_batch(tmp_path: Path, limit: int) -> None:
    assert _fit(tmp_path, limit_train_batches=limit) == _reference_order(7)


def test_validation_inside_an_epoch_does_not_change_the_batches(tmp_path: Path) -> None:
    assert _fit(tmp_path, validation_every=2) == _reference_order(7)


@pytest.mark.parametrize("step", [3, 4, 5, 7, 10, 13])
def test_resumed_training_continues_with_the_next_batch(
    tmp_path: Path, step: int
) -> None:
    """Resume inside the first pass, at its end and in later passes, with another seed."""
    _fit(tmp_path, steps=step)
    resumed = _fit(tmp_path, seed=99, checkpoint=tmp_path / f"step={step}.ckpt")
    assert resumed == _reference_order(7)[step:]


def test_an_epoch_has_the_batches_of_one_pass() -> None:
    data = _data()
    data.setup("fit")
    torch.manual_seed(7)
    loader = data.train_dataloader()
    batches = [batch["input_ids"].flatten().tolist() for batch in loader]
    assert len(loader) == TRAIN_ROWS // BATCH_SIZE
    assert batches == list(itertools.islice(_reference_order(7), len(loader)))
