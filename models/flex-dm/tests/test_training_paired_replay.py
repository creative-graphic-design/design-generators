import base64
import gzip
import json
import struct
from collections.abc import Sequence
from math import prod
from types import SimpleNamespace
from typing import cast
import pytest
import torch

from flex_dm.training.paired_replay import PairedReplayCursor

_MISSING = object()
_UNJOINABLE = object()


class Dataset(list[int]):
    dataset_name = "crello"
    _features_description = {"type": "int"}
    _columns = {
        "type": {
            "type": "categorical",
            "shape": (1,),
            "is_sequence": True,
            "input_dim": 8,
        }
    }

    def fingerprint_index(self) -> dict[str, int]:
        return {f"{value:016x}": i for i, value in enumerate(self)}

    def collate_fn(self, rows: list[int]) -> dict[str, torch.Tensor]:
        return {"id": torch.tensor(rows)}


class DifferentDataset(Dataset):
    dataset_name = "rico"


class ReplayLoaderDataset:
    dataset_name = "crello"
    _features_description = {"type": "int", "left": "float"}
    _columns = {
        "length": {
            "type": "categorical",
            "shape": (1,),
            "is_sequence": False,
            "input_dim": 4,
        },
        "type": {
            "type": "categorical",
            "shape": (1,),
            "is_sequence": True,
            "input_dim": 8,
        },
        "left": {
            "type": "numerical",
            "shape": (1,),
            "is_sequence": True,
            "input_dim": None,
        },
    }

    def __init__(self, data_dir, dataset_name, split, sample_order=None) -> None:
        del data_dir, dataset_name, sample_order
        self.values = tuple(range(468)) if split == "train" else (1000,)

    def __len__(self) -> int:
        return len(self.values)

    def fingerprint_index(self) -> dict[str, int]:
        return {f"{value:016x}": index for index, value in enumerate(self.values)}

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        value = self.values[index]
        return {
            "length": torch.tensor([1]),
            "type": torch.tensor([[value % 8], [(value + 1) % 8]]),
            "left": torch.tensor([[value / 1000], [(value + 1) / 1000]]),
        }

    def collate_fn(
        self, rows: Sequence[dict[str, torch.Tensor]]
    ) -> dict[str, torch.Tensor]:
        return {key: torch.stack([row[key] for row in rows]) for key in self._columns}


def _write_tape(path, rows) -> None:
    path.write_bytes(gzip.compress("\n".join(map(json.dumps, rows)).encode()))


def _mask(batch_size: int) -> dict[str, object]:
    packed = bytearray((batch_size + 7) // 8)
    packed[0] = 1
    return {
        "shape": [batch_size, 1],
        "bits": base64.b64encode(packed).decode("ascii"),
    }


def _delta() -> dict[str, object]:
    return {
        "dtype": "<i4",
        "trailing_shape": [1],
        "candidate_count": 1,
        "actions_2bit_lsb_first_b64": "AA==",
        "random_values_c_order_little_endian_b64": "",
    }


def _loader_mask(shape: tuple[int, ...], positions: set[int]) -> dict[str, object]:
    bits = bytearray((prod(shape) + 7) // 8)
    for position in positions:
        bits[position // 8] |= 1 << (position % 8)

    return {"shape": list(shape), "bits": base64.b64encode(bits).decode("ascii")}


def _loader_delta(
    dtype: str, action: int, random_values: bytes = b""
) -> dict[str, object]:
    return {
        "dtype": dtype,
        "trailing_shape": [1],
        "candidate_count": 1,
        "actions_2bit_lsb_first_b64": base64.b64encode(bytes([action])).decode("ascii"),
        "random_values_c_order_little_endian_b64": base64.b64encode(
            random_values
        ).decode("ascii"),
    }


def _loader_row(
    phase: str, epoch: int, index: int, ids: Sequence[int]
) -> dict[str, object]:
    batch_size = len(ids)
    return {
        "phase": phase,
        "epoch_1based": epoch,
        "batch_0based": index,
        "record_fingerprints_farmhash64": [f"{value:016x}" for value in ids],
        "task_ids": [value % 7 for value in ids],
        "masks": {
            "length": _loader_mask((batch_size, 1), set()),
            "type": _loader_mask((batch_size, 2), {0}),
            "left": _loader_mask((batch_size, 2), {3 if batch_size > 1 else 1}),
        },
        "modified_input_deltas": {
            "type": _loader_delta("<i4", 2, struct.pack("<i", 7)),
            "left": _loader_delta("<f4", 1),
        },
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
        "modified_input_deltas": {"type": _delta()},
    }


def test_cursor_keeps_batch_carry_and_fit_validation(tmp_path) -> None:
    rows = [
        _row("train", 1, 0, list(range(256))),
        _row("train", 1, 1, list(range(256, 468)) + list(range(44))),
        _row("validation", 1, 0, [1000]),
        _row("train", 2, 0, list(range(44, 300))),
    ]
    rows[0]["modified_input_deltas"] = {
        "type": {
            **_delta(),
            "actions_2bit_lsb_first_b64": base64.b64encode(b"\x02").decode(),
            "random_values_c_order_little_endian_b64": base64.b64encode(
                struct.pack("<i", 42)
            ).decode(),
        }
    }
    path = tmp_path / "tape.jsonl.gz"
    _write_tape(path, rows)
    cursor = PairedReplayCursor(
        path, {"train": Dataset(range(468)), "validation": Dataset([1000])}
    )
    train_batches = list(cursor.batches("train", 1))
    assert train_batches[0]["_paired_replay_actions_type"].tolist() == [2]
    assert train_batches[0]["_paired_replay_random_type"].tolist() == [[42]]
    assert next(cursor.batches("validation", 1))["_paired_replay_mask_type"].item()
    assert next(cursor.batches("train", 2))["id"].tolist()[:2] == [44, 45]


def test_cursor_accepts_consecutive_train_epochs_without_validation(tmp_path) -> None:
    rows = [_row("train", 1), _row("train", 2)]
    path = tmp_path / "train-without-validation.jsonl.gz"
    _write_tape(path, rows)
    cursor = PairedReplayCursor(
        path, {"train": Dataset(range(256)), "validation": Dataset([1000])}
    )

    assert len(list(cursor.batches("train", 1))) == 1
    assert len(list(cursor.batches("train", 2))) == 1


def test_cursor_rejects_repeats_within_a_complete_train_pass(tmp_path) -> None:
    path = tmp_path / "repeated-train-pass.jsonl.gz"
    _write_tape(path, [_row("train", 1, ids=[0] * 256)])
    cursor = PairedReplayCursor(
        path, {"train": Dataset(range(256)), "validation": Dataset([1000])}
    )

    with pytest.raises(ValueError, match="train pass fingerprint coverage mismatch"):
        list(cursor.batches("train", 1))


def test_cursor_rejects_repeats_in_final_partial_train_pass(tmp_path) -> None:
    path = tmp_path / "repeated-final-train-pass-fragment.jsonl.gz"
    rows = [
        _row("train", 1, 0, range(256)),
        _row(
            "train",
            1,
            1,
            list(range(256, 300)) + list(range(150)) + list(range(149, 211)),
        ),
    ]
    _write_tape(path, rows)
    cursor = PairedReplayCursor(
        path, {"train": Dataset(range(300)), "validation": Dataset([1000])}
    )
    list(cursor.batches("train", 1))
    cursor.acknowledge_batch("train", 1, 0)
    cursor.acknowledge_batch("train", 1, 1)

    with pytest.raises(ValueError, match="train pass contains repeated fingerprints"):
        cursor.finish_fit()


def test_cursor_keeps_validation_coverage_strict(tmp_path) -> None:
    train = list(range(256))
    validation = list(range(1000, 1512))
    rows = [
        _row("train", 1, ids=train),
        _row("validation", 1, 0, validation[:256]),
        _row("validation", 1, 1, validation[256:300] + validation[:212]),
        _row("train", 2, ids=train),
    ]
    path = tmp_path / "incomplete-validation-coverage.jsonl.gz"
    _write_tape(path, rows)
    cursor = PairedReplayCursor(
        path, {"train": Dataset(train), "validation": Dataset(validation)}
    )
    list(cursor.batches("train", 1))

    with pytest.raises(ValueError, match="validation fingerprint coverage mismatch"):
        list(cursor.batches("validation", 1))


@pytest.mark.parametrize(
    ("rows", "next_phase", "next_epoch", "error"),
    [
        (
            [_row("train", 1), _row("train", 2)],
            "validation",
            1,
            "tape validation batch count mismatch",
        ),
        (
            [_row("train", 1), _row("validation", 1, ids=[1000]), _row("train", 2)],
            "train",
            2,
            "tape phase/epoch mismatch",
        ),
    ],
)
def test_cursor_rejects_validation_schedule_mismatch(
    rows: list[dict[str, object]],
    next_phase: str,
    next_epoch: int,
    error: str,
    tmp_path,
) -> None:
    path = tmp_path / "wrong-validation-schedule.jsonl.gz"
    _write_tape(path, rows)
    cursor = PairedReplayCursor(
        path, {"train": Dataset(range(256)), "validation": Dataset([1000])}
    )
    list(cursor.batches("train", 1))

    with pytest.raises(ValueError, match=error):
        list(cursor.batches(next_phase, next_epoch))


def test_cursor_requires_fit_start_and_tape_end(tmp_path) -> None:
    path = tmp_path / "bounded-fit-tape.jsonl.gz"
    _write_tape(path, [_row("train", 1), _row("train", 2)])
    cursor = PairedReplayCursor(
        path, {"train": Dataset(range(256)), "validation": Dataset([1000])}
    )
    cursor.start_fit()
    list(cursor.batches("train", 1))
    with pytest.raises(ValueError, match="unprocessed batches"):
        cursor.finish_fit()

    _write_tape(path, [_row("validation", 1, ids=[1000])])
    cursor = PairedReplayCursor(
        path, {"train": Dataset(range(256)), "validation": Dataset([1000])}
    )
    with pytest.raises(ValueError, match="must start with train epoch 1"):
        cursor.start_fit()


def test_cursor_rejects_out_of_order_batch_acknowledgement(tmp_path) -> None:
    path = tmp_path / "out-of-order-ack-tape.jsonl.gz"
    _write_tape(path, [_row("train", 1), _row("train", 1, 1, range(256, 512))])
    cursor = PairedReplayCursor(
        path, {"train": Dataset(range(512)), "validation": Dataset([1000])}
    )
    list(cursor.batch_requests("train", 1))

    with pytest.raises(ValueError, match="out of order"):
        cursor.acknowledge_batch("train", 1, 1)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("descriptor", {"dtype": "<i8"}, "invalid tape input delta"),
        ("dtype", "<f4", "invalid tape input delta"),
        ("trailing_shape", [2], "invalid tape input delta"),
        ("candidate_count", True, "invalid tape input delta"),
        ("candidate_count", 2, "invalid tape input delta"),
        ("actions_2bit_lsb_first_b64", "%%%", "invalid base64"),
        ("actions_2bit_lsb_first_b64", "", "action byte count mismatch"),
        ("actions_2bit_lsb_first_b64", "BA==", "padding bits"),
        ("actions_2bit_lsb_first_b64", "Aw==", "invalid action"),
        ("random_values_c_order_little_endian_b64", "AA==", "byte count"),
        ("features", {}, "features do not match"),
    ],
)
def test_cursor_rejects_invalid_input_deltas(
    field: str, value: object, error: str, tmp_path
) -> None:
    row = _row()
    deltas = cast(dict[str, object], row["modified_input_deltas"])
    if field == "features":
        row["modified_input_deltas"] = value
    elif field == "descriptor":
        deltas["type"] = value
    else:
        cast(dict[str, object], deltas["type"])[field] = value

    path = tmp_path / "bad-delta.jsonl.gz"
    _write_tape(path, [row])
    cursor = PairedReplayCursor(
        path, {"train": Dataset(range(256)), "validation": Dataset([1000])}
    )
    with pytest.raises(ValueError, match=error):
        next(cursor.batches("train", 1))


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
        ("epoch_1based", 2, "batch count mismatch", "train", False),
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


def test_paired_loaders_preserve_batches_and_corruption_with_workers(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from flex_dm.training import datamodule as datamodule_module
    from flex_dm.training.lightning_module import FlexDmTrainingModule

    rows = [
        _loader_row("train", 1, 0, list(range(256))),
        _loader_row("train", 1, 1, list(range(256, 468)) + list(range(44))),
        _loader_row("validation", 1, 0, [1000]),
        _loader_row("train", 2, 0, list(range(44, 300))),
        _loader_row("train", 2, 1, list(range(300, 468)) + list(range(88))),
    ]
    path = tmp_path / "workers-tape.jsonl.gz"
    _write_tape(path, rows)
    monkeypatch.setattr(datamodule_module, "FlexDmTfrecordDataset", ReplayLoaderDataset)

    training = object.__new__(FlexDmTrainingModule)
    torch.nn.Module.__init__(training)
    training.paired_replay = True
    training.model = SimpleNamespace(
        config=SimpleNamespace(input_columns=ReplayLoaderDataset._columns)
    )

    def capture(num_workers: int) -> list[dict[str, object]]:
        data = datamodule_module.FlexDmDataModule(
            data_dir=str(tmp_path),
            dataset_name="crello",
            num_workers=num_workers,
            paired_replay=True,
            paired_replay_tape_path=str(path),
        )
        data.setup("fit")
        data.trainer = SimpleNamespace(current_epoch=0, sanity_checking=False)
        train_loader = data.train_dataloader()
        val_loader = data.val_dataloader()
        observed = []
        for batch in train_loader:
            observed.append(_capture_prepared_batch(training, batch))

        for batch in val_loader:
            observed.append(_capture_prepared_batch(training, batch))

        data.trainer.current_epoch = 1
        for batch in train_loader:
            observed.append(_capture_prepared_batch(training, batch))

        return observed

    single_worker = capture(0)
    multiple_workers = capture(2)
    assert len(single_worker) == len(multiple_workers) == 5
    for first, second in zip(single_worker, multiple_workers, strict=True):
        _assert_tensor_mappings_equal(first, second)

    assert single_worker[0]["modified"]["type"][0, 0, 0].item() == 7
    assert single_worker[0]["modified"]["left"][1, 1, 0].item() == 10.0


@pytest.mark.parametrize("num_workers", [0, 2])
def test_fit_end_rejects_a_prefetched_but_unprocessed_train_batch(
    monkeypatch: pytest.MonkeyPatch, tmp_path, num_workers: int
) -> None:
    from flex_dm.training import datamodule as datamodule_module
    from flex_dm.training.lightning_module import FlexDmTrainingModule

    class Dataset512(ReplayLoaderDataset):
        def __init__(self, data_dir, dataset_name, split, sample_order=None) -> None:
            super().__init__(data_dir, dataset_name, split, sample_order)
            if split == "train":
                self.values = tuple(range(512))

    path = tmp_path / "truncated-workers-tape.jsonl.gz"
    _write_tape(
        path,
        [
            _loader_row("train", 1, 0, list(range(256))),
            _loader_row("train", 1, 1, list(range(256, 512))),
        ],
    )
    monkeypatch.setattr(datamodule_module, "FlexDmTfrecordDataset", Dataset512)
    data = datamodule_module.FlexDmDataModule(
        data_dir=str(tmp_path),
        dataset_name="crello",
        num_workers=num_workers,
        paired_replay=True,
        paired_replay_tape_path=str(path),
    )
    data.setup("fit")
    data.trainer = SimpleNamespace(current_epoch=0, sanity_checking=False)
    data.replay_cursor.start_fit()
    training = object.__new__(FlexDmTrainingModule)
    torch.nn.Module.__init__(training)
    training.paired_replay = True
    training._trainer = SimpleNamespace(datamodule=data)

    batch = next(iter(data.train_dataloader()))
    training._acknowledge_replay_batch(batch, "train", 0)

    with pytest.raises(ValueError):
        training.on_fit_end()


@pytest.mark.parametrize(("max_epochs", "validation_every"), [(2, 1), (4, 3)])
def test_paired_loaders_follow_validation_cadence_with_workers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    max_epochs: int,
    validation_every: int,
) -> None:
    from flex_dm.training import datamodule as datamodule_module
    from flex_dm.training.lightning_module import FlexDmTrainingModule

    train_ids = [
        [((batch * 256) + offset) % 468 for offset in range(256)]
        for batch in range(max_epochs * 2)
    ]
    rows = []
    for epoch in range(1, max_epochs + 1):
        rows.extend(
            _loader_row("train", epoch, index, train_ids[(epoch - 1) * 2 + index])
            for index in range(2)
        )
        if epoch % validation_every == 0:
            rows.append(_loader_row("validation", epoch, 0, [1000]))

    path = tmp_path / "scheduled-workers-tape.jsonl.gz"
    _write_tape(path, rows)
    monkeypatch.setattr(datamodule_module, "FlexDmTfrecordDataset", ReplayLoaderDataset)
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "0")
    training = object.__new__(FlexDmTrainingModule)
    torch.nn.Module.__init__(training)
    training.paired_replay = True
    training.model = SimpleNamespace(
        config=SimpleNamespace(input_columns=ReplayLoaderDataset._columns)
    )

    def capture(num_workers: int) -> list[dict[str, object]]:
        data = datamodule_module.FlexDmDataModule(
            data_dir=str(tmp_path),
            dataset_name="crello",
            num_workers=num_workers,
            paired_replay=True,
            paired_replay_tape_path=str(path),
        )
        data.setup("fit")
        data.trainer = SimpleNamespace(current_epoch=0, sanity_checking=False)
        training._trainer = SimpleNamespace(datamodule=data)
        training.on_fit_start()
        train_loader = data.train_dataloader()
        val_loader = data.val_dataloader()
        observed = []

        def process(batch, phase: str, batch_index: int) -> None:
            observed.append(_capture_prepared_batch(training, batch))
            identity = batch["_paired_replay_identity"]
            data.replay_cursor.acknowledge_batch(phase, *identity[1:].tolist())

        for epoch in range(1, max_epochs + 1):
            data.trainer.current_epoch = epoch - 1
            for batch_index, batch in enumerate(train_loader):
                process(batch, "train", batch_index)

            if epoch % validation_every == 0:
                for batch_index, batch in enumerate(val_loader):
                    process(batch, "validation", batch_index)

        training.on_fit_end()
        return observed

    single_worker = capture(0)
    multiple_workers = capture(2)
    assert len(single_worker) == len(multiple_workers)
    assert len(single_worker) == max_epochs * 2 + max_epochs // validation_every
    for first, second in zip(single_worker, multiple_workers, strict=True):
        _assert_tensor_mappings_equal(first, second)


def _capture_prepared_batch(
    training, batch: dict[str, torch.Tensor]
) -> dict[str, object]:
    modified, targets, masks, tasks = training.prepare_batch(batch)
    return {
        "batch": {key: value.clone() for key, value in batch.items()},
        "modified": {key: value.clone() for key, value in modified.items()},
        "targets": {key: value.clone() for key, value in targets.items()},
        "masks": {key: value.clone() for key, value in masks.items()},
        "tasks": tasks.clone(),
    }


def _assert_tensor_mappings_equal(
    first: dict[str, object], second: dict[str, object]
) -> None:
    assert first.keys() == second.keys()
    for key in first:
        left, right = first[key], second[key]
        if isinstance(left, dict) and isinstance(right, dict):
            _assert_tensor_mappings_equal(left, right)
        else:
            assert isinstance(left, torch.Tensor)
            assert isinstance(right, torch.Tensor)
            assert torch.equal(left, right)
