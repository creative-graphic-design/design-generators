"""Checkpoint conversion for the released MVANet weights."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Final, TypedDict, cast

import torch
from jaxtyping import Shaped
from laygen.nn.swin_transformer import convert_swin_state_dict

from .configuration_mvanet import MVANetConfig
from .image_processing_mvanet import MVANetImageProcessor
from .modeling_mvanet import MVANetModel

CONVERSION_REPORT: Final[str] = "conversion_report.json"


class ConversionReport(TypedDict):
    """Checkpoint keys and conversion outcomes recorded beside model weights."""

    checkpoint_sha256: str
    checkpoint_name: str
    source_key_count: int
    ignored_training_keys: list[str]
    missing_keys: list[str]
    unexpected_keys: list[str]


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def convert_checkpoint(checkpoint: Path, output_dir: Path) -> ConversionReport:
    """Convert ``Model_80.pth`` into a Transformers model directory."""
    model = MVANetModel(MVANetConfig())
    state = cast(
        dict[str, Shaped[torch.Tensor, "..."]],
        torch.load(checkpoint, map_location="cpu", weights_only=True),
    )
    if not isinstance(state, dict):
        raise TypeError("Expected a state dictionary in the checkpoint")

    source_state: dict[str, Shaped[torch.Tensor, ...]] = {
        key.removeprefix("module."): value for key, value in state.items()
    }
    backbone_prefix = "backbone."
    backbone_state: dict[str, Shaped[torch.Tensor, ...]] = {
        key.removeprefix(backbone_prefix): value
        for key, value in source_state.items()
        if key.startswith(backbone_prefix)
    }
    converted_backbone: dict[str, Shaped[torch.Tensor, ...]] = {
        f"mvanet.backbone.model.{key}": value
        for key, value in convert_swin_state_dict(backbone_state).items()
    }
    normalized: dict[str, Shaped[torch.Tensor, ...]] = {
        **{
            f"mvanet.{key}": value
            for key, value in source_state.items()
            if not key.startswith(backbone_prefix)
        },
        **converted_backbone,
    }
    target_keys = set(model.state_dict())
    ignored_keys = sorted(
        key
        for key in normalized
        if key not in target_keys and not key.endswith("relative_position_index")
    )
    unknown_backbone_keys = [
        key for key in ignored_keys if key.startswith("mvanet.backbone.")
    ]
    if unknown_backbone_keys:
        raise RuntimeError(f"Unmapped Swin checkpoint keys: {unknown_backbone_keys}")

    inference_state: dict[str, Shaped[torch.Tensor, ...]] = {
        key: value for key, value in normalized.items() if key in target_keys
    }
    missing, unexpected = model.load_state_dict(inference_state, strict=False)
    missing = [key for key in missing if not key.endswith("relative_position_index")]
    unexpected = [
        key for key in unexpected if not key.endswith("relative_position_index")
    ]
    report: ConversionReport = {
        "checkpoint_sha256": sha256_file(checkpoint),
        "checkpoint_name": checkpoint.name,
        "source_key_count": len(normalized),
        "ignored_training_keys": ignored_keys,
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
    }
    if missing or unexpected:
        raise RuntimeError(json.dumps(report, indent=2, sort_keys=True))

    model.eval()
    model.save_pretrained(output_dir, safe_serialization=True)
    MVANetImageProcessor().save_pretrained(output_dir)
    (output_dir / CONVERSION_REPORT).write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    return report
