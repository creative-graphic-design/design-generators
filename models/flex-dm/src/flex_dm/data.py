"""Resolve original Flex-DM dataset files from a downloaded asset root."""

from __future__ import annotations

from pathlib import Path


def resolve_original_data_dir(asset_root: Path, dataset_name: str) -> Path:
    """Return the directory containing the extracted original dataset files."""
    data_dir = asset_root / "data" / dataset_name / dataset_name
    if (
        (data_dir / "count.json").is_file()
        and (data_dir / "vocabulary.json").is_file()
        and next(data_dir.glob("*.tfrecord"), None) is not None
    ):
        return data_dir.resolve()

    raise FileNotFoundError(
        f"could not find original Flex-DM dataset files under {data_dir}; "
        "expected count.json, "
        "vocabulary.json, and at least one TFRecord shard"
    )
