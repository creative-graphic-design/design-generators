import base64
import gzip
import json
from collections.abc import Sequence
from typing import cast
import pytest
import torch

from flex_dm.training.paired_replay import PairedReplayCursor

_MISSING = object()
_UNJOINABLE = object()


class Dataset(list[int]):
    dataset_name = "crello"
    _features_description = {"type": "int"}

    def fingerprint_index(self) -> dict[str, int]:
        return {f"{value:016x}": i for i, value in enumerate(self)}

    def collate_fn(self, rows: list[int]) -> dict[str, torch.Tensor]:
        return {"id": torch.tensor(rows)}


class DifferentDataset(Dataset):
    dataset_name = "rico"


def _write_tape(path, rows) -> None:
    path.write_bytes(gzip.compress("\n".join(map(json.dumps, rows)).encode()))


def _mask(batch_size: int) -> dict[str, object]:
    packed = bytearray((batch_size + 7) // 8)
    packed[0] = 1
    return {
        "shape": [batch_size, 1],
        "bits": base64.b64encode(packed).decode("ascii"),
    }


def _row(
    phase: str = "train",
    epoch: int = 1,
    index: int = 0,
    ids: Sequence[int] = range(256),
    tasks: list[object] | None = None,
) -> dict[str, object]:
    fingerprints = [f"{value:016x}" for value in ids]
    return {
        "phase": phase,
        "epoch_1based": epoch,
        "batch_0based": index,
        "record_fingerprints_farmhash64": fingerprints,
        "task_ids": [1] * len(fingerprints) if tasks is None else tasks,
        "masks": {"type": _mask(len(fingerprints))},
    }


def test_cursor_keeps_batch_carry_and_fit_validation(tmp_path) -> None:
    rows = [
        _row("train", 1, 0, list(range(256))),
        _row("train", 1, 1, list(range(256, 468)) + list(range(44))),
        _row("validation", 1, 0, [1000]),
        _row("train", 2, 0, list(range(44, 300))),
    ]
    path = tmp_path / "tape.jsonl.gz"
    _write_tape(path, rows)
    cursor = PairedReplayCursor(
        path, {"train": Dataset(range(468)), "validation": Dataset([1000])}
    )
    list(cursor.batches("train", 1))
    assert next(cursor.batches("validation", 1))["_paired_replay_mask_type"].item()
    assert next(cursor.batches("train", 2))["id"].tolist()[:2] == [44, 45]


@pytest.mark.parametrize(
    ("field", "value", "error", "phase", "after_first"),
    [
        ("row", [], "invalid paired replay tape row", "train", False),
        ("phase", True, "invalid paired replay tape row", "train", False),
        ("phase", _MISSING, "invalid paired replay tape row", "train", False),
        ("phase", 1, "invalid paired replay tape row", "train", False),
        ("phase", "test", "invalid paired replay tape row", "train", False),
        ("epoch_1based", True, "invalid paired replay tape row", "train", False),
        ("epoch_1based", _MISSING, "invalid paired replay tape row", "train", False),
        ("epoch_1based", 1.0, "invalid paired replay tape row", "train", False),
        ("epoch_1based", 0, "invalid paired replay tape row", "train", False),
        ("epoch_1based", -1, "invalid paired replay tape row", "train", False),
        ("epoch_1based", 2, "phase/epoch mismatch", "train", False),
        ("batch_0based", True, "invalid paired replay tape row", "train", False),
        ("batch_0based", _MISSING, "invalid paired replay tape row", "train", False),
        ("batch_0based", 1.0, "invalid paired replay tape row", "train", False),
        ("batch_0based", -1, "invalid paired replay tape row", "train", False),
        ("batch_0based", 1, "out of range", "train", False),
        ("batch_0based", 0, "batch index mismatch", "train", True),
        (
            "record_fingerprints_farmhash64",
            {},
            "invalid paired replay tape row",
            "train",
            False,
        ),
        (
            "record_fingerprints_farmhash64",
            _MISSING,
            "invalid paired replay tape row",
            "train",
            False,
        ),
        (
            "record_fingerprints_farmhash64",
            ["0000000000000000"] * 255,
            "batch boundary mismatch",
            "train",
            False,
        ),
        (
            "record_fingerprints_farmhash64",
            ["000000000000000"] * 256,
            "invalid paired replay tape row",
            "train",
            False,
        ),
        (
            "record_fingerprints_farmhash64",
            ["000000000000000G"] * 256,
            "invalid paired replay tape row",
            "train",
            False,
        ),
        (
            "record_fingerprints_farmhash64",
            ["000000000000000A"] * 256,
            "invalid paired replay tape row",
            "train",
            False,
        ),
        (
            "record_fingerprints_farmhash64",
            [0] * 256,
            "invalid paired replay tape row",
            "train",
            False,
        ),
        (
            "record_fingerprints_farmhash64",
            _UNJOINABLE,
            "fingerprints do not join",
            "train",
            False,
        ),
        ("task_ids", {}, "invalid paired replay tape row", "train", False),
        ("task_ids", _MISSING, "invalid paired replay tape row", "train", False),
        ("task_ids", [True] * 256, "invalid paired replay tape row", "train", False),
        ("task_ids", [1.0] * 256, "invalid paired replay tape row", "train", False),
        (
            "task_ids",
            [-1] + [1] * 255,
            "invalid paired replay tape row",
            "train",
            False,
        ),
        ("task_ids", [7] + [1] * 255, "out of range", "train", False),
        ("task_ids", [1] * 255, "batch boundary mismatch", "train", False),
        ("masks", [], "invalid paired replay tape row", "train", False),
        ("masks", _MISSING, "invalid paired replay tape row", "train", False),
        ("masks", {}, "features do not match", "train", False),
        ("masks", {"unknown": _mask(256)}, "features do not match", "train", False),
        ("masks.type", [], "invalid paired replay tape row", "train", False),
        (
            "masks.type",
            {"shape": [256, 1], "bits": "", "extra": 1},
            "invalid paired replay tape row",
            "train",
            False,
        ),
        (
            "masks.type",
            {"shape": [256, 1]},
            "invalid paired replay tape row",
            "train",
            False,
        ),
        ("masks.type.shape", [], "invalid paired replay tape row", "train", False),
        ("masks.type.shape", 256, "invalid paired replay tape row", "train", False),
        (
            "masks.type.shape",
            _MISSING,
            "invalid paired replay tape row",
            "train",
            False,
        ),
        (
            "masks.type.shape",
            [True, 1],
            "invalid paired replay tape row",
            "train",
            False,
        ),
        (
            "masks.type.shape",
            [256.0, 1],
            "invalid paired replay tape row",
            "train",
            False,
        ),
        ("masks.type.shape", [0, 1], "invalid paired replay tape row", "train", False),
        ("masks.type.shape", [-1, 1], "invalid paired replay tape row", "train", False),
        ("masks.type.shape", [255, 1], "batch size mismatch", "train", False),
        ("masks.type.bits", 1, "invalid paired replay tape row", "train", False),
        ("masks.type.bits", _MISSING, "invalid paired replay tape row", "train", False),
        ("masks.type.bits", "%%%", "invalid base64", "train", False),
        ("masks.type.bits", "", "byte count mismatch", "train", False),
        ("masks.type.bits", "gA==", "padding bits", "validation", False),
        ("stream", "empty", "batch count mismatch", "train", False),
        ("stream", "early next phase", "batch count mismatch", "train", False),
        (
            "constructor",
            "missing split",
            "requires train and validation",
            "train",
            False,
        ),
        ("constructor", "dataset mismatch", "same dataset", "train", False),
        ("constructor", "overlap", "fingerprints overlap", "train", False),
    ],
)
def test_cursor_rejects_inconsistent_tape(
    field: str, value: object, error: str, phase: str, after_first: bool, tmp_path
) -> None:
    ids = [1000] if phase == "validation" else list(range(256))
    row: object = _row(phase, ids=ids)
    if field == "row":
        row = value
    elif field not in {"constructor", "stream"}:
        parts = field.split(".")
        target = cast(dict[str, object], row)
        for part in parts[:-1]:
            target = cast(dict[str, object], target[part])

        if value is _MISSING:
            del target[parts[-1]]
        elif value is _UNJOINABLE:
            target[parts[-1]] = [f"{item:016x}" for item in range(1000, 1256)]
        else:
            target[parts[-1]] = value

    rows = [_row(), row] if after_first else [row]
    if field == "stream":
        rows = [] if value == "empty" else [_row("validation", ids=[1000])]
    datasets = {"train": Dataset(range(256)), "validation": Dataset([1000])}

    if field == "constructor":
        if value == "missing split":
            datasets.pop("validation")
        elif value == "dataset mismatch":
            datasets["validation"] = DifferentDataset([1000])
        else:
            datasets["train"] = Dataset([1000])

    path = tmp_path / "bad-tape.jsonl.gz"
    _write_tape(path, rows)
    if field == "constructor":
        with pytest.raises(ValueError, match=error):
            PairedReplayCursor(path, datasets)

        return

    cursor = PairedReplayCursor(path, datasets)
    batches = cursor.batches(phase, 1)
    if after_first:
        next(batches)

    with pytest.raises(ValueError, match=error):
        list(batches)
