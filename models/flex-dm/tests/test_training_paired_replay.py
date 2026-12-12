import gzip
import json
from collections.abc import Sequence

import pytest
import torch

from flex_dm.training.paired_replay import PairedReplayCursor

_FailureCase = tuple[dict[str, object] | None, list[int] | None, str]


class Dataset(list[int]):
    def fingerprint_index(self) -> dict[str, int]:
        return {f"{value:016x}": i for i, value in enumerate(self)}

    def collate_fn(self, rows: list[int]) -> dict[str, torch.Tensor]:
        return {"id": torch.tensor(rows)}


def _write_tape(path, rows) -> None:
    path.write_bytes(gzip.compress("\n".join(map(json.dumps, rows)).encode()))


def _row(
    phase: str = "train",
    epoch: int = 1,
    index: int = 0,
    ids: Sequence[int] = range(256),
    tasks: list[int | float] | None = None,
) -> dict[str, object]:
    masks = {"type": {"shape": [1, 1], "bits": "AQ=="}} if phase == "validation" else {}
    return {
        "phase": phase,
        "epoch_1based": epoch,
        "batch_0based": index,
        "record_fingerprints_farmhash64": [f"{value:016x}" for value in ids],
        "task_ids": [1] * len(ids) if tasks is None else tasks,
        "masks": masks,
    }


def _mask_row(bits: str) -> dict[str, object]:
    return {**_row(), "masks": {"type": {"shape": [1], "bits": bits}}}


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
    "case",
    [
        (_row(), None, "requires train and validation"),
        (_row(), [0], "overlap across splits"),
        (_row(epoch=2), [1000], "phase/epoch mismatch"),
        (_row(index=1), [1000], "batch index mismatch"),
        (_row(tasks=[]), [1000], "record/task count mismatch"),
        *[(_row(tasks=[task] * 256), [1000], "bad task ID") for task in (True, 1.0)],
        (_mask_row(""), [1000], "mask byte count mismatch"),
        (_mask_row("AQI="), [1000], "mask byte count mismatch"),
        (_mask_row("gA=="), [1000], "padding bits must be zero"),
        (_row(ids=[0, 2]), [1000], "batch boundary mismatch"),
        (_row(ids=range(1000, 1256)), [1000], "fingerprints do not join"),
        (None, [1000], "batch count mismatch"),
        (_row("validation", ids=[1000]), [1000], "batch count mismatch"),
    ],
)
def test_cursor_rejects_inconsistent_tape(case: _FailureCase, tmp_path) -> None:
    row, validation, error = case
    datasets = {"train": Dataset(range(256))}
    if validation is not None:
        datasets["validation"] = Dataset(validation)

    path = tmp_path / "bad-tape.jsonl.gz"
    _write_tape(path, [] if row is None else [row])
    with pytest.raises(ValueError, match=error):
        next(PairedReplayCursor(path, datasets).batches("train", 1))
