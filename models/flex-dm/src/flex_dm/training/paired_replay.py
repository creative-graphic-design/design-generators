"""Stream taped Flex-DM batches and join their record fingerprints."""

import base64
import binascii
import gzip
import json
from collections.abc import Iterator, Mapping
from math import prod
from pathlib import Path
from typing import Annotated, Literal

from jaxtyping import Shaped
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError
import torch
from torch import Tensor

from ..data_specs import attribute_groups_for_dataset
from .dataset import FlexDmTfrecordDataset

_BATCH_SIZE = 256
TASK_IDS_KEY = "_paired_replay_task_ids"
MASK_KEY_PREFIX = "_paired_replay_mask_"
_DatasetSplits = Mapping[str, FlexDmTfrecordDataset]


class _StrictModel(BaseModel):
    model_config = ConfigDict(strict=True)


class _MaskDescriptor(_StrictModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    shape: Annotated[list[Annotated[int, Field(gt=0)]], Field(min_length=1)]
    bits: str


class _TapeRow(_StrictModel):
    phase: Literal["train", "validation"]
    epoch_1based: Annotated[int, Field(gt=0)]
    batch_0based: Annotated[int, Field(ge=0)]
    record_fingerprints_farmhash64: list[
        Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{16}$")]
    ]
    task_ids: list[Annotated[int, Field(ge=0)]]
    masks: dict[str, _MaskDescriptor]


def _decode_mask(raw: _MaskDescriptor, batch_size: int) -> Shaped[Tensor, "..."]:
    if raw.shape[0] != batch_size:
        raise ValueError("tape mask batch size mismatch")

    try:
        encoded = base64.b64decode(raw.bits, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("invalid base64 in tape mask") from exc

    shape = tuple(raw.shape)
    packed = np.frombuffer(encoded, dtype=np.uint8)
    size = prod(shape)
    if packed.size != (size + 7) // 8:
        raise ValueError("tape mask byte count mismatch")
    elif size % 8 and packed[-1] >> (size % 8):
        raise ValueError("tape mask padding bits must be zero")

    mask = np.unpackbits(packed, bitorder="little")[:size]
    return torch.from_numpy(mask.astype(bool).reshape(shape))


def _decode_masks(
    value: Mapping[str, _MaskDescriptor], batch_size: int, sequence_features: set[str]
) -> dict[str, Shaped[Tensor, "..."]]:
    if set(value) != sequence_features:
        raise ValueError("tape mask features do not match the dataset")

    return {
        f"{MASK_KEY_PREFIX}{key}": _decode_mask(raw, batch_size)
        for key, raw in value.items()
    }


class PairedReplayCursor:
    """Join each split once and retain only the next tape row while streaming."""

    def __init__(self, path: Path, datasets: _DatasetSplits) -> None:
        """Open the tape and index both dataset splits."""
        if set(datasets) != {"train", "validation"}:
            raise ValueError("paired replay requires train and validation datasets")

        self._pending: _TapeRow | None = None
        self._datasets = datasets
        self._indices = {name: ds.fingerprint_index() for name, ds in datasets.items()}
        train, validation = self._datasets["train"], self._datasets["validation"]
        if train.dataset_name != validation.dataset_name:
            raise ValueError("paired replay splits must use the same dataset")

        self._task_count = 2 + len(attribute_groups_for_dataset(train.dataset_name))
        if self._indices["train"].keys() & self._indices["validation"].keys():
            raise ValueError("FarmHash64 fingerprints overlap across splits")

        self._stream = gzip.open(path, "rt", encoding="utf-8")

    def _peek(self) -> _TapeRow | None:
        if self._pending is None and (line := self._stream.readline()):
            try:
                self._pending = _TapeRow.model_validate(json.loads(line))
            except (json.JSONDecodeError, ValidationError) as exc:
                raise ValueError("invalid paired replay tape row") from exc

        return self._pending

    def batches(
        self, phase: Literal["train", "validation"], epoch: int
    ) -> Iterator[dict[str, Shaped[Tensor, "..."]]]:
        """Yield the recorded batches for one trainer epoch."""
        index = 0
        split = self._indices[phase]
        seen: set[str] = set()
        expected = (len(self._datasets[phase]) + 255) // _BATCH_SIZE
        while (row := self._peek()) is not None:
            if (row.phase, row.epoch_1based) != (phase, epoch):
                following = (
                    ("validation", epoch) if phase == "train" else ("train", epoch + 1)
                )
                if (row.phase, row.epoch_1based) == following:
                    if index != expected or seen != split.keys():
                        raise ValueError(f"tape {phase} batch count mismatch")

                    return

                raise ValueError("tape phase/epoch mismatch")

            if row.batch_0based >= expected:
                raise ValueError("tape batch index out of range")

            if row.batch_0based != index:
                raise ValueError("tape batch index mismatch")

            fingerprints, tasks = row.record_fingerprints_farmhash64, row.task_ids
            expected_size = (
                _BATCH_SIZE
                if phase == "train"
                else min(_BATCH_SIZE, len(self._datasets[phase]) - index * _BATCH_SIZE)
            )
            if len(fingerprints) != expected_size or len(tasks) != expected_size:
                raise ValueError("tape batch boundary mismatch")

            if any(task >= self._task_count for task in tasks):
                raise ValueError("tape task ID out of range")

            masks = _decode_masks(
                row.masks,
                expected_size,
                set(self._datasets[phase]._features_description),
            )
            try:
                indices = [split[fingerprint] for fingerprint in fingerprints]
            except (KeyError, TypeError) as exc:
                raise ValueError(f"tape fingerprints do not join to {phase}") from exc

            seen.update(fingerprints)
            batch: dict[str, Shaped[Tensor, "..."]] = self._datasets[phase].collate_fn(
                [self._datasets[phase][record] for record in indices]
            )
            batch[TASK_IDS_KEY] = torch.tensor(tasks, dtype=torch.long)
            batch.update(masks)
            self._pending = None
            index += 1
            yield batch

        if index != expected or seen != split.keys():
            raise ValueError(f"tape {phase} batch count mismatch")
