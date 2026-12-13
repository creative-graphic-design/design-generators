"""Stream taped Flex-DM batches and join their record fingerprints."""

import base64
import gzip
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from math import prod
from pathlib import Path
from typing import Literal, TypeAlias, TypedDict, cast

from jaxtyping import Shaped
import numpy as np
import torch
from torch import Tensor

from ..configuration_flex_dm import FlexDmColumnSpec
from ..data_specs import attribute_groups_for_dataset
from .dataset import FlexDmTfrecordDataset

_BATCH_SIZE = 256
TASK_IDS_KEY = "_paired_replay_task_ids"
IDENTITY_KEY = "_paired_replay_identity"
MASK_KEY_PREFIX = "_paired_replay_mask_"
DELTA_ACTION_PREFIX = "_paired_replay_actions_"
DELTA_RANDOM_PREFIX = "_paired_replay_random_"
_DatasetSplits = Mapping[str, FlexDmTfrecordDataset]
_JSONValue: TypeAlias = (
    str | int | float | bool | None | list["_JSONValue"] | dict[str, "_JSONValue"]
)


_PackedMask = TypedDict("_PackedMask", {"shape": list[int], "bits": str})
_PackedDelta = TypedDict(
    "_PackedDelta",
    {
        "dtype": str,
        "trailing_shape": list[int],
        "candidate_count": int,
        "actions_2bit_lsb_first_b64": str,
        "random_values_c_order_little_endian_b64": str,
    },
)


class _TapeRow(TypedDict):
    phase: Literal["train", "validation"]
    epoch_1based: int
    batch_0based: int
    record_fingerprints_farmhash64: list[str]
    task_ids: list[int]
    masks: dict[str, _PackedMask]
    modified_input_deltas: dict[str, _PackedDelta]


@dataclass(frozen=True, slots=True)
class _ReplayBatchRequest:
    phase: Literal["train", "validation"]
    epoch: int
    batch_index: int
    indices: tuple[int, ...]
    tasks: Shaped[Tensor, "batch"]
    masks: dict[str, Shaped[Tensor, "..."]]
    deltas: dict[str, Shaped[Tensor, "..."]]


def materialize_replay_batch(
    dataset: FlexDmTfrecordDataset, request: _ReplayBatchRequest
) -> dict[str, Shaped[Tensor, "..."]]:
    """Decode and collate one cursor request in its assigned process."""
    batch = dataset.collate_fn([dataset[index] for index in request.indices])
    batch[TASK_IDS_KEY] = request.tasks
    batch[IDENTITY_KEY] = torch.tensor(
        (0 if request.phase == "train" else 1, request.epoch, request.batch_index),
        dtype=torch.long,
    )
    batch.update(request.masks)
    batch.update(request.deltas)
    return batch


def _decode_mask(raw: _JSONValue, batch_size: int) -> Shaped[Tensor, "..."]:
    if type(raw) is not dict or set(raw) != {"shape", "bits"}:
        raise ValueError("invalid paired replay tape row")

    descriptor = cast(dict[str, _JSONValue], raw)
    shape_value, bits = descriptor["shape"], descriptor["bits"]
    if type(shape_value) is not list or not shape_value:
        raise ValueError("invalid paired replay tape row")

    shape: list[int] = []
    for dimension in shape_value:
        if type(dimension) is not int or dimension < 1:
            raise ValueError("invalid paired replay tape row")

        shape.append(dimension)

    if type(bits) is not str:
        raise ValueError("invalid paired replay tape row")

    if shape[0] != batch_size:
        raise ValueError("tape mask batch size mismatch")

    try:
        encoded = base64.b64decode(bits, validate=True)
    except ValueError as exc:
        raise ValueError("invalid base64 in tape mask") from exc

    shape_tuple = tuple(shape)
    packed = np.frombuffer(encoded, dtype=np.uint8)
    size = prod(shape_tuple)
    if packed.size != (size + 7) // 8:
        raise ValueError("tape mask byte count mismatch")

    if size % 8 and packed[-1] >> (size % 8):
        raise ValueError("tape mask padding bits must be zero")

    mask = np.unpackbits(packed, bitorder="little")[:size]
    return torch.from_numpy(mask.astype(bool).reshape(shape_tuple))


def _decode_masks(
    value: _JSONValue, batch_size: int, mask_features: set[str]
) -> dict[str, Shaped[Tensor, "..."]]:
    if type(value) is not dict or any(type(key) is not str for key in value):
        raise ValueError("invalid paired replay tape row")

    masks = cast(dict[str, _JSONValue], value)
    if set(masks) != mask_features:
        raise ValueError("tape mask features do not match the dataset")

    return {
        f"{MASK_KEY_PREFIX}{key}": _decode_mask(raw, batch_size)
        for key, raw in masks.items()
    }


def _decode_modified_input_deltas(
    value: _JSONValue,
    sequence_features: set[str],
    columns: Mapping[str, FlexDmColumnSpec],
    masks: Mapping[str, Shaped[Tensor, "..."]],
) -> dict[str, Shaped[Tensor, "..."]]:
    if type(value) is not dict or any(type(key) is not str for key in value):
        raise ValueError("invalid paired replay tape row")

    deltas = cast(dict[str, _JSONValue], value)
    if set(deltas) != sequence_features:
        raise ValueError("tape input-delta features do not match the dataset")

    decoded: dict[str, Shaped[Tensor, "..."]] = {}
    fields = {
        "dtype",
        "trailing_shape",
        "candidate_count",
        "actions_2bit_lsb_first_b64",
        "random_values_c_order_little_endian_b64",
    }
    for key, raw in deltas.items():
        if type(raw) is not dict or set(raw) != fields:
            raise ValueError("invalid tape input delta")

        descriptor = cast(dict[str, _JSONValue], raw)
        column = columns[key]
        dtype = descriptor["dtype"]
        shape_value = descriptor["trailing_shape"]
        count = descriptor["candidate_count"]
        actions_value = descriptor["actions_2bit_lsb_first_b64"]
        random_value = descriptor["random_values_c_order_little_endian_b64"]
        expected_dtype = "<i4" if column["type"] == "categorical" else "<f4"
        expected_shape = column["shape"]
        if (
            type(dtype) is not str
            or dtype != expected_dtype
            or type(shape_value) is not list
            or any(type(size) is not int or size < 1 for size in shape_value)
            or tuple(shape_value) != expected_shape
            or type(count) is not int
            or count < 0
            or count != int(masks[key].sum().item())
            or type(actions_value) is not str
            or type(random_value) is not str
        ):
            raise ValueError("invalid tape input delta")

        try:
            action_bytes = base64.b64decode(actions_value, validate=True)
            random_bytes = base64.b64decode(random_value, validate=True)
        except ValueError as exc:
            raise ValueError("invalid base64 in tape input delta") from exc

        packed = np.frombuffer(action_bytes, dtype=np.uint8)
        if packed.size != (count + 3) // 4:
            raise ValueError("tape input-delta action byte count mismatch")

        if count % 4 and packed[-1] >> (2 * (count % 4)):
            raise ValueError("tape input-delta padding bits must be zero")

        positions = np.arange(count)
        actions = (packed[positions // 4] >> (2 * (positions % 4))) & 0x03
        if np.any(actions == 3):
            raise ValueError("tape input delta contains an invalid action")

        random_count = int(np.count_nonzero(actions == 2))
        wire_dtype = np.dtype(expected_dtype)
        random_shape = (random_count, *expected_shape)
        if len(random_bytes) != prod(random_shape) * wire_dtype.itemsize:
            raise ValueError("tape input-delta random-value byte count mismatch")

        random_array = np.frombuffer(random_bytes, dtype=wire_dtype).reshape(
            random_shape
        )
        decoded[f"{DELTA_ACTION_PREFIX}{key}"] = torch.from_numpy(actions.copy())
        decoded[f"{DELTA_RANDOM_PREFIX}{key}"] = torch.from_numpy(random_array.copy())

    return decoded


def _validate_row(
    value: _JSONValue,
    lengths: Mapping[str, int],
    sequence_features: Mapping[str, set[str]],
    columns: Mapping[str, Mapping[str, FlexDmColumnSpec]],
    task_count: int,
) -> tuple[
    _TapeRow,
    dict[str, Shaped[Tensor, "..."]],
    dict[str, Shaped[Tensor, "..."]],
]:
    """Check each JSON field before joining, decoding, or tensor conversion."""
    if type(value) is not dict:
        raise ValueError("invalid paired replay tape row")

    row = cast(dict[str, _JSONValue], value)
    phase, epoch, index = (
        row.get("phase"),
        row.get("epoch_1based"),
        row.get("batch_0based"),
    )
    if type(phase) is not str or phase not in lengths:
        raise ValueError("invalid paired replay tape row")

    if type(epoch) is not int or epoch < 1:
        raise ValueError("invalid paired replay tape row")

    if type(index) is not int or index < 0:
        raise ValueError("invalid paired replay tape row")

    batch_count = (lengths[phase] + _BATCH_SIZE - 1) // _BATCH_SIZE
    if index >= batch_count:
        raise ValueError("tape batch index out of range")

    batch_size = (
        _BATCH_SIZE
        if phase == "train"
        else min(_BATCH_SIZE, lengths[phase] - index * _BATCH_SIZE)
    )
    fingerprint_values = row.get("record_fingerprints_farmhash64")
    task_values = row.get("task_ids")
    if type(fingerprint_values) is not list or type(task_values) is not list:
        raise ValueError("invalid paired replay tape row")

    fingerprints: list[str] = []
    for fingerprint in fingerprint_values:
        if (
            type(fingerprint) is not str
            or len(fingerprint) != 16
            or any(character not in "0123456789abcdef" for character in fingerprint)
        ):
            raise ValueError("invalid paired replay tape row")

        fingerprints.append(fingerprint)

    tasks: list[int] = []
    for task in task_values:
        if type(task) is not int or task < 0:
            raise ValueError("invalid paired replay tape row")

        if task >= task_count:
            raise ValueError("tape task ID out of range")

        tasks.append(task)

    if len(fingerprints) != batch_size or len(tasks) != batch_size:
        raise ValueError("tape batch boundary mismatch")

    decoded_masks = _decode_masks(row.get("masks"), batch_size, set(columns[phase]))
    decoded_deltas = _decode_modified_input_deltas(
        row.get("modified_input_deltas"),
        sequence_features[phase],
        columns[phase],
        {
            key: decoded_masks[f"{MASK_KEY_PREFIX}{key}"]
            for key in sequence_features[phase]
        },
    )
    return cast(_TapeRow, value), decoded_masks, decoded_deltas


class PairedReplayCursor:
    """Join each split once and retain only the next tape row while streaming."""

    def __init__(self, path: Path, datasets: _DatasetSplits) -> None:
        """Open the tape and index both dataset splits."""
        if set(datasets) != {"train", "validation"}:
            raise ValueError("paired replay requires train and validation datasets")

        self._pending: (
            tuple[
                _TapeRow,
                dict[str, Shaped[Tensor, "..."]],
                dict[str, Shaped[Tensor, "..."]],
            ]
            | None
        ) = None
        self._datasets = datasets
        self._lengths = {name: len(dataset) for name, dataset in datasets.items()}
        self._indices = {name: ds.fingerprint_index() for name, ds in datasets.items()}
        train, validation = self._datasets["train"], self._datasets["validation"]
        if train.dataset_name != validation.dataset_name:
            raise ValueError("paired replay splits must use the same dataset")

        self._sequence_features = {
            name: set(dataset._features_description)
            for name, dataset in datasets.items()
        }
        self._columns = {
            name: cast(Mapping[str, FlexDmColumnSpec], dataset._columns)
            for name, dataset in datasets.items()
        }
        self._task_count = 2 + len(attribute_groups_for_dataset(train.dataset_name))
        if self._indices["train"].keys() & self._indices["validation"].keys():
            raise ValueError("FarmHash64 fingerprints overlap across splits")

        # The reference repeats a shuffled split before batching, so epoch slices overlap.
        self._train_pass_fingerprints: set[str] = set()
        self._train_pass_records_seen = 0
        self._issued: list[tuple[Literal["train", "validation"], int, int]] = []
        self._acknowledged = 0
        self._stream = gzip.open(path, "rt", encoding="utf-8")

    def _peek(
        self,
    ) -> (
        tuple[
            _TapeRow,
            dict[str, Shaped[Tensor, "..."]],
            dict[str, Shaped[Tensor, "..."]],
        ]
        | None
    ):
        if self._pending is None and (line := self._stream.readline()):
            try:
                value = cast(_JSONValue, json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError("invalid paired replay tape row") from exc

            self._pending = _validate_row(
                value,
                self._lengths,
                self._sequence_features,
                self._columns,
                self._task_count,
            )

        return self._pending

    def start_fit(self) -> None:
        """Require the tape to begin with the first training epoch."""
        pending = self._peek()
        if pending is None:
            raise ValueError("paired replay tape must start with train epoch 1")

        row = pending[0]
        if (row["phase"], row["epoch_1based"], row["batch_0based"]) != (
            "train",
            1,
            0,
        ):
            raise ValueError("paired replay tape must start with train epoch 1")

    def finish_fit(self) -> None:
        """Require the fit to consume the complete tape."""
        if self._peek() is not None or self._acknowledged != len(self._issued):
            raise ValueError("paired replay tape has unprocessed batches at fit end")

        if self._train_pass_records_seen != len(self._train_pass_fingerprints):
            raise ValueError("tape train pass contains repeated fingerprints")

        self._stream.close()

    def acknowledge_batch(
        self, phase: Literal["train", "validation"], epoch: int, batch_index: int
    ) -> None:
        """Accept only the next tape request completed by a Lightning step."""
        identity = (phase, epoch, batch_index)
        if self._issued[self._acknowledged : self._acknowledged + 1] != [identity]:
            raise ValueError(
                "paired replay batch acknowledgement is missing or out of order"
            )

        self._acknowledged += 1

    def batch_requests(
        self, phase: Literal["train", "validation"], epoch: int
    ) -> Iterator[_ReplayBatchRequest]:
        """Yield ordered tape requests while the cursor stays in this process."""
        index = 0
        split = self._indices[phase]
        seen: set[str] = set()
        expected = (self._lengths[phase] + 255) // _BATCH_SIZE
        while (pending := self._peek()) is not None:
            row, masks, deltas = pending
            if (row["phase"], row["epoch_1based"]) != (phase, epoch):
                following = {("train", epoch + 1)}
                if phase == "train":
                    following.add(("validation", epoch))

                if (row["phase"], row["epoch_1based"]) in following:
                    if index != expected:
                        raise ValueError(f"tape {phase} batch count mismatch")

                    if phase == "validation" and seen != split.keys():
                        raise ValueError(
                            "tape validation fingerprint coverage mismatch"
                        )

                    return

                raise ValueError("tape phase/epoch mismatch")

            if row["batch_0based"] != index:
                raise ValueError("tape batch index mismatch")

            fingerprints = row["record_fingerprints_farmhash64"]
            tasks = row["task_ids"]
            try:
                indices = [split[fingerprint] for fingerprint in fingerprints]
            except (KeyError, TypeError) as exc:
                raise ValueError(f"tape fingerprints do not join to {phase}") from exc

            if phase == "validation":
                seen.update(fingerprints)
            else:
                # Check complete split-sized windows rather than individual epochs.
                for fingerprint in fingerprints:
                    self._train_pass_fingerprints.add(fingerprint)
                    self._train_pass_records_seen += 1
                    if self._train_pass_records_seen == self._lengths["train"]:
                        if self._train_pass_fingerprints != split.keys():
                            raise ValueError(
                                "tape train pass fingerprint coverage mismatch"
                            )

                        self._train_pass_fingerprints.clear()
                        self._train_pass_records_seen = 0

            request = _ReplayBatchRequest(
                phase=phase,
                epoch=epoch,
                batch_index=index,
                indices=tuple(indices),
                tasks=torch.tensor(tasks, dtype=torch.long),
                masks=masks,
                deltas=deltas,
            )
            self._issued.append((phase, epoch, index))
            self._pending = None
            index += 1
            yield request

        if index != expected:
            raise ValueError(f"tape {phase} batch count mismatch")

        if phase == "validation" and seen != split.keys():
            raise ValueError("tape validation fingerprint coverage mismatch")

    def batches(
        self, phase: Literal["train", "validation"], epoch: int
    ) -> Iterator[dict[str, Shaped[Tensor, "..."]]]:
        """Yield recorded batches synchronously for direct cursor consumers."""
        for request in self.batch_requests(phase, epoch):
            yield materialize_replay_batch(self._datasets[phase], request)
