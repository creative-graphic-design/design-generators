import base64
import gzip
import json

import torch


def test_cursor_keeps_batch_carry_and_fit_validation(tmp_path) -> None:
    from flex_dm.training.paired_replay import PairedReplayCursor

    class Dataset(list[int]):
        def fingerprint_index(self) -> dict[str, int]:
            return {f"{value:016x}": i for i, value in enumerate(self)}

        def collate_fn(self, rows: list[int]) -> dict[str, torch.Tensor]:
            return {"id": torch.tensor(rows)}

    def row(phase: str, epoch: int, index: int, ids: list[int]):
        bits = base64.b64encode(bytes([255]) * ((len(ids) + 7) // 8)).decode()
        return {
            "phase": phase,
            "epoch_1based": epoch,
            "batch_0based": index,
            "record_fingerprints_farmhash64": [f"{value:016x}" for value in ids],
            "task_ids": [1] * len(ids),
            "masks": {"type": {"shape": [len(ids), 1], "bits": bits}},
        }

    rows = [
        row("train", 1, 0, list(range(256))),
        row("train", 1, 1, list(range(256, 468)) + list(range(44))),
        row("validation", 1, 0, [1000]),
        row("train", 2, 0, list(range(44, 300))),
    ]
    path = tmp_path / "tape.jsonl.gz"
    path.write_bytes(
        gzip.compress("".join(json.dumps(value) + "\n" for value in rows).encode())
    )

    cursor = PairedReplayCursor(
        path, {"train": Dataset(list(range(468))), "validation": Dataset([1000])}
    )
    train = list(cursor.batches("train", 1))
    assert train[1]["id"].tolist()[-1] == 43
    assert train[1]["_paired_replay_task_ids"].tolist() == [1] * 256
    validation = next(cursor.batches("validation", 1))
    assert validation["id"].tolist() == [1000]
    assert validation["_paired_replay_mask_type"].tolist() == [[True]]
    assert next(cursor.batches("train", 2))["id"].tolist()[:2] == [44, 45]
