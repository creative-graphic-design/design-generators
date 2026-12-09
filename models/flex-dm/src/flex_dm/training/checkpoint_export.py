"""Export Flex-DM Lightning checkpoints for package evaluation."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path

import torch

from ..configuration_flex_dm import FlexDmConfig
from ..modeling_flex_dm import FlexDmForMaskedDocumentModeling


def export_training_checkpoint(
    checkpoint_path: str | Path,
    model_config_name_or_path: str | Path,
    output_dir: str | Path,
) -> Path:
    """Export a package Lightning checkpoint as a ``from_pretrained`` model."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("checkpoint must contain a Lightning checkpoint mapping")

    hyper_parameters = checkpoint.get("hyper_parameters")
    state_dict = checkpoint.get("state_dict")
    if not isinstance(hyper_parameters, Mapping) or not isinstance(state_dict, Mapping):
        raise ValueError(
            "checkpoint must contain Lightning hyper_parameters and state_dict"
        )

    masking_method = hyper_parameters.get("masking_method")
    if not isinstance(masking_method, str):
        raise ValueError("checkpoint hyper_parameters must contain masking_method")

    model_state_dict = {
        key.removeprefix("model."): value
        for key, value in state_dict.items()
        if isinstance(key, str) and key.startswith("model.")
    }
    if not model_state_dict:
        raise ValueError("checkpoint has no Flex-DM model weights")

    config = FlexDmConfig.from_pretrained(
        model_config_name_or_path, masking_method=masking_method
    )
    model = FlexDmForMaskedDocumentModeling(config)
    model.load_state_dict(model_state_dict, strict=True)
    model.save_pretrained(output_dir)
    return Path(output_dir)


def main() -> None:
    """Export a Lightning checkpoint for ``flex-dm-evaluate``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    export_training_checkpoint(args.checkpoint, args.model_config, args.output_dir)
    print(f"wrote evaluation checkpoint to {args.output_dir}")


if __name__ == "__main__":
    main()
