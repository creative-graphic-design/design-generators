"""LightningDataModule for LayoutDiffusion training."""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable, Iterator, Sequence, Sized
from pathlib import Path
from typing import cast

import torch
from jaxtyping import Shaped, UInt8
from laygen.common.bbox import BoxFormat
from lightning.pytorch import LightningDataModule
from torch.utils.data import (
    BatchSampler,
    DataLoader,
    Dataset,
    RandomSampler,
    Sampler,
    SequentialSampler,
)

from ..configuration_layout_diffusion import LayoutDiffusionConfig
from ..labels import default_id2label
from .config import (
    LayoutDiffusionTrainingDatasetName,
    LayoutDiffusionTrainingDatasetSource,
    LayoutDiffusionTrainingSplit,
    LayoutDiffusionTrainingTransform,
)
from .dataset import (
    LayoutDiffusionDataset,
    LayoutDiffusionProcessedDataset,
    LayoutDiffusionSyntheticDataset,
)
from .vocab import build_training_tokenizer


# The reference training starts one validation batch every 2,000 updates, from update 1.
_REFERENCE_VALIDATION_INTERVAL = 2_000


class _TrainingStreamBatchSampler(Sampler[list[int]]):
    """Read one endless stream of batches, as the reference training does.

    The reference reads pass after pass over the data and skips batches only once,
    before the first update. The stream is therefore not cut at the epochs of the
    trainer. Each iteration starts at the first batch that is not trained yet and
    yields as many batches as one pass has.

    The order depends only on ``rng_state`` and the number of trained batches. The
    validation, the worker processes and a restart do not change it.
    """

    def __init__(
        self,
        batches: BatchSampler[int],
        *,
        skipped: int,
        rng_state: UInt8[torch.Tensor, "state"],
        trained_batches: Callable[[], int],
        draws_before_pass: Callable[[int, int, int], None],
    ) -> None:
        self.batches = batches
        self.skipped = skipped
        self.trained_batches = trained_batches
        self.draws_before_pass = draws_before_pass
        self._first_pass = (0, -skipped, rng_state)
        self._current_pass = self._first_pass

    def __len__(self) -> int:
        return len(self.batches)

    def __iter__(self) -> Iterator[list[int]]:
        start = self.trained_batches()
        return itertools.islice(self._from(start), len(self))

    def _from(self, start: int) -> Iterator[list[int]]:
        """Yield the stream from one training batch on, without an end."""
        if start < self._current_pass[1]:
            self._current_pass = self._first_pass

        number, first, state = self._current_pass
        while len(self) > 0:
            self._current_pass = (number, first, state)
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(state)
                self.draws_before_pass(number, first - len(self), first)
                # A data loader draws a seed for its workers before every pass.
                torch.empty((), dtype=torch.int64).random_()
                batches = list(self.batches)
                state = torch.get_rng_state()

            yield from batches[max(0, start - first) :]
            number, first = number + 1, first + len(self)


class LayoutDiffusionDataModule(LightningDataModule):
    """Package-local LightningDataModule for LayoutDiffusion data."""

    def __init__(
        self,
        *,
        dataset_name: LayoutDiffusionTrainingDatasetName = "publaynet",
        config: LayoutDiffusionConfig,
        batch_size: int = 64,
        max_num_elements: int | None = None,
        num_workers: int = 4,
        box_format: BoxFormat | str = BoxFormat.xywh,
        normalized: bool = True,
        synthetic_size: int | None = None,
        dataset_source: LayoutDiffusionTrainingDatasetSource = "hf",
        processed_data_dir: str | None = None,
        vocab_file: str | None = None,
        preconsume_train_batches: int = 0,
        processed_stream_rng_warmup: bool = False,
        train_transforms: Sequence[LayoutDiffusionTrainingTransform] | None = (
            "LexicographicOrder",
        ),
    ) -> None:
        """Initialize datamodule settings."""
        super().__init__()
        if preconsume_train_batches < 0:
            raise ValueError("preconsume_train_batches must be non-negative")

        if dataset_source == "hf" and (
            vocab_file is not None or config.id2label != default_id2label(dataset_name)
        ):
            raise ValueError(
                "hf source with non-default id2label is not supported: dataset "
                "numeric labels would be interpreted under a different id2label; "
                "use dataset_source='processed'"
            )

        if vocab_file is not None:
            _validate_vocab_label_count(vocab_file, dataset_name)

        self.dataset_name: LayoutDiffusionTrainingDatasetName = dataset_name
        self.config = config
        self.batch_size = batch_size
        self.max_num_elements = max_num_elements or self.config.max_num_elements

        self.num_workers = num_workers
        self.box_format = box_format
        self.normalized = normalized
        self.synthetic_size = synthetic_size
        self.dataset_source = dataset_source
        self.processed_data_dir = processed_data_dir

        self.vocab_file = vocab_file
        self.preconsume_train_batches = preconsume_train_batches
        self.processed_stream_rng_warmup = processed_stream_rng_warmup
        self.train_transforms = tuple(train_transforms or ())

        unsupported = set(self.train_transforms) - {"LexicographicOrder"}
        if unsupported:
            raise ValueError(
                f"Unsupported LayoutDiffusion train transforms: {unsupported}"
            )

        self.tokenizer = build_training_tokenizer(self.config, vocab_file=vocab_file)
        self._stream_rng_state: UInt8[torch.Tensor, "state"] | None = None
        self.train_dataset: (
            Dataset[dict[str, Shaped[torch.Tensor, ...] | str]] | None
        ) = None
        self.val_dataset: Dataset[dict[str, Shaped[torch.Tensor, ...] | str]] | None = (
            None
        )
        self.test_dataset: (
            Dataset[dict[str, Shaped[torch.Tensor, ...] | str]] | None
        ) = None

    def setup(self, stage: str | None = None) -> None:
        """Open datasets for the requested stage."""
        if stage in {None, "fit"}:
            self.train_dataset = self._dataset("train")
            self.val_dataset = self._dataset("validation")
        if stage in {None, "test"}:
            self.test_dataset = self._dataset("test")

    def state_dict(self) -> dict[str, UInt8[torch.Tensor, "state"]]:
        """Return the random state that fixes the order of the training batches."""
        if self._stream_rng_state is None:
            return {}

        return {"stream_rng_state": self._stream_rng_state}

    def load_state_dict(
        self, state_dict: dict[str, UInt8[torch.Tensor, "state"]]
    ) -> None:
        """Continue the training batches of the checkpointed training."""
        self._stream_rng_state = state_dict["stream_rng_state"]

    def train_dataloader(
        self,
    ) -> DataLoader[dict[str, Shaped[torch.Tensor, ...] | str]]:
        """Return the training dataloader."""
        if self.train_dataset is None:
            self.setup("fit")
        return self._loader(
            self.train_dataset,
            shuffle=self.synthetic_size is None,
            preconsume_batches=self.preconsume_train_batches,
            rng_warmup=self.processed_stream_rng_warmup,
            drop_last=self.dataset_source == "processed",
        )

    def val_dataloader(
        self,
    ) -> DataLoader[dict[str, Shaped[torch.Tensor, ...] | str]]:
        """Return the validation dataloader."""
        if self.val_dataset is None:
            self.setup("fit")
        return self._loader(self.val_dataset, shuffle=False)

    def test_dataloader(
        self,
    ) -> DataLoader[dict[str, Shaped[torch.Tensor, ...] | str]]:
        """Return the test dataloader."""
        if self.test_dataset is None:
            self.setup("test")
        return self._loader(self.test_dataset, shuffle=False)

    def _dataset(
        self, split: LayoutDiffusionTrainingSplit
    ) -> Dataset[dict[str, Shaped[torch.Tensor, ...] | str]]:
        if self.synthetic_size is not None:
            return LayoutDiffusionSyntheticDataset(
                config=self.config,
                size=self.synthetic_size,
                elements=min(3, self.max_num_elements),
            )
        if self.dataset_source == "processed":
            if self.processed_data_dir is None:
                raise ValueError(
                    "processed_data_dir is required when dataset_source='processed'"
                )

            return LayoutDiffusionProcessedDataset(
                dataset_name=self.dataset_name,
                split=split,
                config=self.config,
                tokenizer=self.tokenizer,
                processed_data_dir=self.processed_data_dir,
            )
        return LayoutDiffusionDataset(
            dataset_name=self.dataset_name,
            split=split,
            config=self.config,
            tokenizer=self.tokenizer,
            max_num_elements=self.max_num_elements,
            box_format=self.box_format,
            normalized=self.normalized,
            lexicographic_order=self._uses_lexicographic_order(split),
        )

    def _uses_lexicographic_order(self, split: LayoutDiffusionTrainingSplit) -> bool:
        del split
        return "LexicographicOrder" in self.train_transforms

    def _loader(
        self,
        dataset: Dataset[dict[str, Shaped[torch.Tensor, ...] | str]] | None,
        *,
        shuffle: bool,
        preconsume_batches: int = 0,
        rng_warmup: bool = False,
        drop_last: bool = False,
    ) -> DataLoader[dict[str, Shaped[torch.Tensor, ...] | str]]:
        if dataset is None:
            raise RuntimeError("Dataset has not been initialized")

        if rng_warmup:
            _warmup_processed_stream_rng(self.config.vocab_size)
        if preconsume_batches == 0:
            return DataLoader(
                dataset,
                batch_size=self.batch_size,
                shuffle=shuffle,
                drop_last=drop_last,
                num_workers=self.num_workers,
            )
        sampler: Sampler[int]
        sized_dataset = cast(Sized, dataset)
        if shuffle:
            sampler = RandomSampler(sized_dataset)
        else:
            sampler = SequentialSampler(sized_dataset)
        if self._stream_rng_state is None:
            self._stream_rng_state = torch.get_rng_state()

        return DataLoader(
            dataset,
            batch_sampler=_TrainingStreamBatchSampler(
                BatchSampler(sampler, self.batch_size, drop_last=drop_last),
                skipped=preconsume_batches,
                rng_state=self._stream_rng_state,
                trained_batches=self._trained_batches,
                draws_before_pass=self._reference_draws_before_pass,
            ),
            num_workers=self.num_workers,
        )

    def _trained_batches(self) -> int:
        if self.trainer is None:
            return 0

        return self.trainer.global_step * self.trainer.accumulate_grad_batches

    def _reference_draws_before_pass(
        self, number: int, previous_first: int, first: int
    ) -> None:
        """Repeat what the reference draws from the CPU random state between passes.

        Args:
            number: Number of the pass, from 0.
            previous_first: Training batches before the previous pass.
            first: Training batches before this pass.
        """
        if not self.processed_stream_rng_warmup or number == 0:
            return

        if number == 1:
            # Before its first update, the reference creates its unused embedding twice.
            for _ in range(2):
                torch.nn.Embedding(self.config.vocab_size - 1, 8)

        # The reference starts a pass over the shuffled validation set when it needs
        # one. That draws a seed for the workers and a seed for the order.
        validation_batches = len(cast(Sized, self.val_dataset)) // self.batch_size
        interval = _REFERENCE_VALIDATION_INTERVAL * max(1, validation_batches)
        for batch in range(max(0, previous_first), first):
            if batch % interval == 0:
                torch.empty(2, dtype=torch.int64).random_()


def _warmup_processed_stream_rng(vocab_size: int) -> None:
    random_embedding = torch.nn.Embedding(vocab_size - 1, 8)
    torch.nn.init.normal_(random_embedding.weight)


def _validate_vocab_label_count(
    vocab_file: str, dataset_name: LayoutDiffusionTrainingDatasetName
) -> None:
    raw_vocab = json.loads(Path(vocab_file).read_text(encoding="utf-8"))
    labels = [
        str(token)
        for token in raw_vocab
        if str(token) not in {"START", "END", "UNK", "PAD", "|", "MASK"}
        and not str(token).isdigit()
    ]
    expected = len(default_id2label(dataset_name))
    actual = len(labels)
    if actual != expected:
        raise ValueError(
            "LayoutDiffusion vocab label count mismatch: "
            f"dataset={dataset_name} expects {expected} labels but "
            f"vocab_file={vocab_file} has {actual} labels"
        )
