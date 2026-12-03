"""Convert public BiRefNet safetensors to standard Transformers artifacts."""

from __future__ import annotations

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from jaxtyping import Shaped
from laygen.nn.swin_transformer import convert_swin_state_dict
from safetensors.torch import load_file
from transformers import PreTrainedModel

from .birefnet_checkpoints import CHECKPOINTS
from .configuration_birefnet import BiRefNetConfig
from .image_processing_birefnet import BiRefNetImageProcessor
from .model_card import write_birefnet_model_card
from .modeling_birefnet import BiRefNetModel


def convert_checkpoint(name: str, output_dir: str | Path) -> Path:
    """Download one pinned public checkpoint, convert it, and save both components."""
    try:
        checkpoint = CHECKPOINTS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown BiRefNet checkpoint: {name}") from exc

    source_path = hf_hub_download(
        repo_id=checkpoint.repository,
        filename="model.safetensors",
        revision=checkpoint.revision,
        token=False,
    )

    return convert_checkpoint_file(name, source_path, output_dir)


def convert_checkpoint_file(
    name: str,
    source_path: str | Path,
    output_dir: str | Path,
) -> Path:
    """Convert one local pinned source checkpoint to standard Transformers files."""
    try:
        checkpoint = CHECKPOINTS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown BiRefNet checkpoint: {name}") from exc

    source: dict[str, Shaped[torch.Tensor, ...]] = load_file(
        str(source_path), device="cpu"
    )
    backbone = {
        key.removeprefix("bb."): value
        for key, value in source.items()
        if key.startswith("bb.")
    }
    mapped = convert_swin_state_dict(backbone)
    state = {
        **{f"backbone.model.{key}": value for key, value in mapped.items()},
        **{key: value for key, value in source.items() if not key.startswith("bb.")},
    }
    config = BiRefNetConfig(
        backbone=checkpoint.backbone,
        image_size=checkpoint.image_size,
        architecture_name=name,
    )
    model = BiRefNetModel(config)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [key for key in missing if not key.endswith("relative_position_index")]
    unexpected = [
        key for key in unexpected if not key.endswith("relative_position_index")
    ]
    if missing or unexpected:
        raise ValueError(
            f"Checkpoint key mismatch; missing={missing}, unexpected={unexpected}"
        )

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(destination, safe_serialization=True)
    BiRefNetImageProcessor(size=checkpoint.image_size).save_pretrained(destination)
    write_birefnet_model_card(destination, name)
    return destination


def load_converted_model(path: str | Path) -> PreTrainedModel:
    """Load a locally converted model artifact."""
    return BiRefNetModel.from_pretrained(path, local_files_only=True)
