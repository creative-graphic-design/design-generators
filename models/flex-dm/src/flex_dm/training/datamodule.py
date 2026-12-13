"""Lightning data module for original Flex-DM TFRecords."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from jaxtyping import Shaped
from lightning.pytorch import LightningDataModule
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Sampler

from ..configuration_flex_dm import FlexDmDatasetName
from .dataset import FlexDmTfrecordDataset
from .paired_replay import (
    PairedReplayCursor,
    _ReplayBatchRequest,
    materialize_replay_batch,
)


def _read_sample_order(path: Path | None) -> tuple[int, ...] | None:
    if path is None:
        return None

    return tuple(int(value) for value in path.read_text(encoding="utf-8").splitlines())


@dataclass(slots=True)
class _ReplayBatchDataset(Dataset[dict[str, Shaped[Tensor, "..."]]]):
    dataset: FlexDmTfrecordDataset
    phase: Literal["train", "validation"]

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(
        self, index: _ReplayBatchRequest
    ) -> dict[str, Shaped[Tensor, "..."]]:
        if index.phase != self.phase:
            raise ValueError("paired replay request phase does not match its loader")

        return materialize_replay_batch(self.dataset, index)


@dataclass(slots=True)
class _ReplayRequestSampler(Sampler[_ReplayBatchRequest]):
    owner: FlexDmDataModule
    phase: Literal["train", "validation"]

    def __iter__(self) -> Iterator[_ReplayBatchRequest]:
        if self.owner.trainer is None or self.owner.replay_cursor is None:
            raise RuntimeError("paired replay requires an attached Lightning trainer")

        if self.phase == "validation" and self.owner.trainer.sanity_checking:
            # The pre-fit sanity pass has no corresponding tape batch.
            return

        yield from self.owner.replay_cursor.batch_requests(
            self.phase, self.owner.trainer.current_epoch + 1
        )

    def __len__(self) -> int:
        split = "val" if self.phase == "validation" else "train"
        return (len(self.owner.datasets[split]) + 255) // 256


class FlexDmDataModule(LightningDataModule):
    """Load package-readable Flex-DM TFRecords for Lightning."""

    def __init__(
        self,
        *,
        data_dir: str,
        dataset_name: FlexDmDatasetName | str,
        batch_size: int = 256,
        num_workers: int = 0,
        shuffle_train: bool = True,
        train_order_path: str | None = None,
        val_order_path: str | None = None,
        paired_replay: bool = False,
        paired_replay_tape_path: str | None = None,
    ) -> None:
        """Store the data location and loader settings."""
        super().__init__()
        self.data_dir = Path(data_dir)
        self.dataset_name = dataset_name
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.shuffle_train = shuffle_train
        self.train_order_path = Path(train_order_path) if train_order_path else None
        self.val_order_path = Path(val_order_path) if val_order_path else None
        if paired_replay != (paired_replay_tape_path is not None):
            raise ValueError("paired replay requires exactly one tape path")

        if paired_replay and (
            self.train_order_path
            or self.val_order_path
            or batch_size != 256
            or num_workers < 0
        ):
            raise ValueError(
                "paired replay requires 256-record batches, nonnegative workers, and tape order"
            )

        self.paired_replay = paired_replay
        self.paired_replay_tape_path = (
            Path(paired_replay_tape_path) if paired_replay_tape_path else None
        )
        self.replay_cursor: PairedReplayCursor | None = None
        self.datasets: dict[str, FlexDmTfrecordDataset] = {}

    def setup(self, stage: str | None = None) -> None:
        """Open datasets for the requested trainer stage."""
        if stage in {None, "fit"}:
            self.datasets["train"] = FlexDmTfrecordDataset(
                self.data_dir,
                self.dataset_name,
                "train",
                sample_order=_read_sample_order(self.train_order_path),
            )
            self.datasets["val"] = FlexDmTfrecordDataset(
                self.data_dir,
                self.dataset_name,
                "val",
                sample_order=_read_sample_order(self.val_order_path),
            )

            if self.paired_replay and self.replay_cursor is None:
                self.replay_cursor = PairedReplayCursor(
                    cast(Path, self.paired_replay_tape_path),
                    dict(train=self.datasets["train"], validation=self.datasets["val"]),
                )

        if stage in {None, "test"}:
            self.datasets["test"] = FlexDmTfrecordDataset(
                self.data_dir, self.dataset_name, "test"
            )

    def train_dataloader(
        self,
    ) -> DataLoader[dict[str, Shaped[Tensor, "..."]]]:
        """Return the training loader."""
        if "train" not in self.datasets:
            self.setup("fit")

        return self._loader(
            "train", shuffle=self.shuffle_train and self.train_order_path is None
        )

    def val_dataloader(self) -> DataLoader[dict[str, Shaped[Tensor, "..."]]]:
        """Return the ordered validation loader."""
        if "val" not in self.datasets:
            self.setup("fit")

        return self._loader("val", shuffle=False)

    def test_dataloader(self) -> DataLoader[dict[str, Shaped[Tensor, "..."]]]:
        """Return the ordered test loader."""
        if "test" not in self.datasets:
            self.setup("test")

        return self._loader("test", shuffle=False)

    def _loader(
        self, split: str, *, shuffle: bool
    ) -> DataLoader[dict[str, Shaped[Tensor, "..."]]]:
        if self.paired_replay and split in {"train", "val"}:
            phase = "validation" if split == "val" else "train"
            loader = DataLoader(
                _ReplayBatchDataset(self.datasets[split], phase),
                batch_size=None,
                sampler=_ReplayRequestSampler(self, phase),
                num_workers=self.num_workers,
                prefetch_factor=2 if self.num_workers else None,
                persistent_workers=self.num_workers > 0,
                in_order=True,
            )
            return loader

        dataset = self.datasets[split]
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            collate_fn=dataset.collate_fn,
        )
