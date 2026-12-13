"""Stream taped Flex-DM batches and join their record fingerprints."""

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


_PackedMask = TypedDict("_PackedMask", {"shape": list[int], "bits": str})


class _TapeRow(TypedDict):
    phase: Literal["train", "validation"]
    epoch_1based: int
    batch_0based: int
    record_fingerprints_farmhash64: list[str]
    task_ids: list[int]
    masks: dict[str, _PackedMask]


def _decode_mask(raw: _PackedMask) -> Shaped[Tensor, "..."]:
    shape = tuple(raw["shape"])
    packed = np.frombuffer(base64.b64decode(raw["bits"], validate=True), dtype=np.uint8)
    size = prod(shape)
    if packed.size != (size + 7) // 8:
        raise ValueError("tape mask byte count mismatch")
    elif size % 8 and packed[-1] >> (size % 8):
        raise ValueError("tape mask padding bits must be zero")

    mask = np.unpackbits(packed, bitorder="little")[:size]
    return torch.from_numpy(mask.astype(bool).reshape(shape))


def _decode_masks(value: Mapping[str, _PackedMask]) -> dict[str, Shaped[Tensor, "..."]]:
    return {f"{MASK_KEY_PREFIX}{key}": _decode_mask(raw) for key, raw in value.items()}


class PairedReplayCursor:
    """Join each split once and retain only the next tape row while streaming."""

    def __init__(self, path: Path, datasets: _DatasetSplits) -> None:
        """Open the tape and index both dataset splits."""
        if set(datasets) != {"train", "validation"}:
            raise ValueError("paired replay requires train and validation datasets")

        self._stream = gzip.open(path, "rt", encoding="utf-8")
        self._pending: _TapeRow | None = None
        self._datasets = datasets
        self._indices = {name: ds.fingerprint_index() for name, ds in datasets.items()}
        if self._indices["train"].keys() & self._indices["validation"].keys():
            raise ValueError("FarmHash64 fingerprints overlap across splits")

    def _peek(self) -> _TapeRow | None:
        if self._pending is None and (line := self._stream.readline()):
            self._pending = cast(_TapeRow, json.loads(line))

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
            row_phase, row_epoch = row.get("phase"), row.get("epoch_1based")

            if (row_phase, row_epoch) != (phase, epoch):
                following = (
                    ("validation", epoch) if phase == "train" else ("train", epoch + 1)
                )
                if (row_phase, row_epoch) == following:
                    if index != expected or seen != split.keys():
                        raise ValueError(f"tape {phase} batch count mismatch")

                    return

                raise ValueError("tape phase/epoch mismatch")

            if row.get("batch_0based") != index:
                raise ValueError("tape batch index mismatch")

            fingerprints, tasks = row["record_fingerprints_farmhash64"], row["task_ids"]
            if (
                not isinstance(fingerprints, list)
                or (type(tasks) is not list or not all(type(t) is int for t in tasks))
                or len(fingerprints) != len(tasks)
            ):
                raise ValueError("record/task count mismatch; bad task ID")

            size = len(self._datasets[phase]) - index * _BATCH_SIZE
            expected_size = _BATCH_SIZE if phase == "train" else min(_BATCH_SIZE, size)
            if len(fingerprints) != expected_size:
                raise ValueError("tape batch boundary mismatch")

            try:
                indices = [split[fingerprint] for fingerprint in fingerprints]
            except (KeyError, TypeError) as exc:
                raise ValueError(f"tape fingerprints do not join to {phase}") from exc

            seen.update(fingerprints)
            batch: dict[str, Shaped[Tensor, "..."]] = self._datasets[phase].collate_fn(
                [self._datasets[phase][record] for record in indices]
            )
            batch[TASK_IDS_KEY] = torch.tensor(tasks, dtype=torch.long)
            batch.update(_decode_masks(row["masks"]))
            self._pending = None
            index += 1
            yield batch

        if index != expected or seen != split.keys():
            raise ValueError(f"tape {phase} batch count mismatch")
