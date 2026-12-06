"""Resolve original Flex-DM dataset files from a downloaded asset root."""

from __future__ import annotations

from pathlib import Path


def resolve_original_data_dir(asset_root: Path, dataset_name: str) -> Path:
    """Return the directory containing the extracted original dataset files."""
    dataset_root = asset_root / "data" / dataset_name
    candidates = (dataset_root / dataset_name, dataset_root)
    for candidate in candidates:
        if (
            (candidate / "count.json").is_file()
            and (candidate / "vocabulary.json").is_file()
            and next(candidate.glob("*.tfrecord"), None) is not None
        ):
            return candidate.resolve()

    raise FileNotFoundError(
        "could not find original Flex-DM dataset files in either "
        f"{candidates[0]} or {candidates[1]}; expected count.json, "
        "vocabulary.json, and at least one TFRecord shard"
    )
