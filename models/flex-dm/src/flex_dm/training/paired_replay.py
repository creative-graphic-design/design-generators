"""Stream taped Flex-DM batches and join their record fingerprints."""

from __future__ import annotations

import base64
import gzip
import json
from collections.abc import Iterator, Mapping
from math import prod
from pathlib import Path
from typing import Literal, TypedDict, cast

from jaxtyping import Shaped
import numpy as np
import torch
from torch import Tensor

from .dataset import FlexDmTfrecordDataset

_BATCH_SIZE = 256
TASK_IDS_KEY = "_paired_replay_task_ids"
MASK_KEY_PREFIX = "_paired_replay_mask_"
_DatasetSplits = Mapping[str, FlexDmTfrecordDataset]


class _PackedMask(TypedDict):
    shape: list[int]
    bits: str


class _TapeRow(TypedDict):
    phase: Literal["train", "validation"]
    epoch_1based: int
    batch_0based: int
    record_fingerprints_farmhash64: list[str]
    task_ids: list[int]
    masks: dict[str, _PackedMask]


def _decode_masks(
    value: Mapping[str, _PackedMask],
) -> dict[str, Shaped[Tensor, "..."]]:
    masks = {}
    for key, raw in value.items():
        shape = tuple(raw["shape"])
        packed = base64.b64decode(raw["bits"], validate=True)
        masks[key] = torch.from_numpy(
            np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder="little")[
                : prod(shape)
            ]
            .astype(bool)
            .reshape(shape)
        )

    return masks


class PairedReplayCursor:
    """Join each split once and retain only the next tape row while streaming."""

    def __init__(self, path: Path, datasets: _DatasetSplits) -> None:
        if set(datasets) != {"train", "validation"}:
            raise ValueError("paired replay requires train and validation datasets")

        self._stream = gzip.open(path, "rt", encoding="utf-8")
        self._pending: _TapeRow | None = None
        self._datasets = datasets
        self._indices = {
            phase: dataset.fingerprint_index() for phase, dataset in datasets.items()
        }
        train, validation = self._indices["train"], self._indices["validation"]
        if train.keys() & validation.keys():
            raise ValueError("FarmHash64 fingerprints overlap across splits")

    def _peek(self) -> _TapeRow | None:
        if self._pending is None:
            line = self._stream.readline()
            if not line:
                return None

            self._pending = cast(_TapeRow, json.loads(line))

        return self._pending

    def batches(
        self, phase: Literal["train", "validation"], epoch: int
    ) -> Iterator[dict[str, Shaped[Tensor, "..."]]]:
        index = 0
        split = self._indices[phase]
        seen: set[str] = set()
        expected = (len(self._datasets[phase]) + _BATCH_SIZE - 1) // _BATCH_SIZE
        while (row := self._peek()) is not None:
            row_phase, row_epoch = row.get("phase"), row.get("epoch_1based")

            if (row_phase, row_epoch) != (phase, epoch):
                if (phase, row_phase, row_epoch) in {
                    ("train", "validation", epoch),
                    ("validation", "train", epoch + 1),
                }:
                    if index != expected or seen != split.keys():
                        raise ValueError(f"tape {phase} batch count mismatch")

                    return

                raise ValueError("tape phase/epoch mismatch")

            if row.get("batch_0based") != index:
                raise ValueError("tape batch index mismatch")

            fingerprints, tasks = row["record_fingerprints_farmhash64"], row["task_ids"]
            if (
                not isinstance(fingerprints, list)
                or not isinstance(tasks, list)
                or len(fingerprints) != len(tasks)
            ):
                raise ValueError("tape record/task count mismatch")

            expected_size = (
                _BATCH_SIZE
                if phase == "train"
                else min(_BATCH_SIZE, len(self._datasets[phase]) - index * _BATCH_SIZE)
            )
            if len(fingerprints) != expected_size:
                raise ValueError("tape batch boundary mismatch")

            indices = [
                split[fingerprint]
                for fingerprint in fingerprints
                if isinstance(fingerprint, str) and fingerprint in split
            ]
            if len(indices) != len(fingerprints):
                raise ValueError(f"tape fingerprints do not join to {phase}")

            seen.update(fingerprints)
            batch: dict[str, Shaped[Tensor, "..."]] = self._datasets[phase].collate_fn(
                [self._datasets[phase][record] for record in indices]
            )
            batch[TASK_IDS_KEY] = torch.tensor(tasks, dtype=torch.long)
            batch.update(
                {
                    f"{MASK_KEY_PREFIX}{key}": mask
                    for key, mask in _decode_masks(row["masks"]).items()
                }
            )
            self._pending = None
            index += 1
            yield batch

        if index != expected or seen != split.keys():
            raise ValueError(f"tape {phase} batch count mismatch")
