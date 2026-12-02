"""Convert a LaMa Lightning checkpoint to Transformers serialization."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Final
from zipfile import ZipFile

import torch

from .configuration_lama import LamaConfig
from .image_processing_lama import LamaImageProcessor
from .modeling_lama import LamaModel

CONVERSION_REPORT: Final[str] = "conversion_report.json"


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of a checkpoint file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def convert_original_checkpoint(
    *, checkpoint: Path, output_dir: Path, config: LamaConfig
) -> dict[str, str | int | list[str]]:
    """Convert generator tensors from an upstream Lightning checkpoint.

    Args:
        checkpoint: Released ``best.ckpt`` file.
        output_dir: Destination for standard model and processor files.
        config: Configuration matching the released big-lama checkpoint.

    Returns:
        Conversion metadata with the checkpoint digest and tensor key checks.

    Raises:
        RuntimeError: If source and package tensor keys do not match exactly.
    """
    raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = raw.get("state_dict", raw)
    generator = {
        key.removeprefix("module."): value
        for key, value in state.items()
        if key.removeprefix("module.").startswith("generator.")
    }
    model = LamaModel(config)
    result = model.load_state_dict(generator, strict=False)
    report: dict[str, str | int | list[str]] = {
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": file_sha256(checkpoint),
        "source_revision": config.source_checkpoint_revision or "unspecified",
        "source_key_count": len(generator),
        "missing_keys": list(result.missing_keys),
        "unexpected_keys": list(result.unexpected_keys),
    }
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(json.dumps(report, indent=2, sort_keys=True))

    model.config.checkpoint_sha256 = str(report["checkpoint_sha256"])
    model.save_pretrained(output_dir)
    LamaImageProcessor(modulo=config.modulo).save_pretrained(output_dir)
    (output_dir / CONVERSION_REPORT).write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    return report


def convert_original_checkpoint_archive(
    *,
    source_archive: Path,
    output_dir: Path,
    config: LamaConfig,
    expected_checkpoint_sha256: str,
    expected_config_sha256: str,
) -> dict[str, str | int | list[str]]:
    """Convert verified checkpoint files from the pinned archive."""
    expected_hashes = {
        "big-lama/config.yaml": expected_config_sha256,
        "big-lama/models/best.ckpt": expected_checkpoint_sha256,
    }

    with tempfile.TemporaryDirectory(prefix="lama-checkpoint-") as directory:
        extracted: dict[str, Path] = {}
        with ZipFile(source_archive) as archive:
            members = archive.namelist()
            for member, expected_hash in expected_hashes.items():
                member_path = PurePosixPath(member)
                if ".." in member_path.parts or members.count(member) != 1:
                    raise ValueError(f"checkpoint archive has an invalid {member}")

                path = Path(directory) / member_path.name
                with archive.open(member) as source, path.open("wb") as output:
                    shutil.copyfileobj(source, output)

                if file_sha256(path) != expected_hash:
                    raise RuntimeError(f"invalid archive digest for {member}")

                extracted[member] = path

        return convert_original_checkpoint(
            checkpoint=extracted["big-lama/models/best.ckpt"],
            output_dir=output_dir,
            config=config,
        )
