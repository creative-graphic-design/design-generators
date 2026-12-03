"""Transformers model interface for MVANet."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch
from jaxtyping import Float
from transformers import PreTrainedModel
from transformers.utils import ModelOutput

from .configuration_mvanet import MVANetConfig
from .modeling_mvanet import MVANetCore


@dataclass
class MVANetOutput(ModelOutput):
    """Logits predicted for each input image."""

    logits: Float[torch.Tensor, "batch 1 height width"]


class MVANetModel(PreTrainedModel):
    """Predict dichotomous object masks from RGB images."""

    config_class = MVANetConfig
    base_model_prefix = "mvanet"
    main_input_name = "pixel_values"
    _tied_weights_keys: ClassVar[list[str]] = []

    def __init__(self, config: MVANetConfig) -> None:
        """Initialize the released architecture from its configuration."""
        super().__init__(config)
        self.all_tied_weights_keys: dict[str, str] = {}
        self.mvanet = MVANetCore()

    def forward(
        self, pixel_values: Float[torch.Tensor, "batch 3 height width"]
    ) -> MVANetOutput:
        """Run one forward pass on normalized images."""
        return MVANetOutput(logits=self.mvanet(pixel_values))
