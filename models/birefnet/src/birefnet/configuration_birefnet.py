"""Configuration for converted BiRefNet checkpoints."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

from laygen.nn.swin_transformer import SwinArchitecture
from transformers import PretrainedConfig


class BiRefNetConfig(PretrainedConfig):
    """Store the backbone and image geometry for a BiRefNet checkpoint."""

    model_type = "birefnet"

    def __init__(
        self,
        backbone: SwinArchitecture = "swin_large_patch4_window12_384",
        image_size: tuple[int, int] = (1024, 1024),
        architecture_name: str = "BiRefNet",
        **kwargs: str | float | bool | None,
    ) -> None:
        """Initialize the image segmentation configuration."""
        cast(Callable[..., None], super().__init__)(**kwargs)
        self.backbone = backbone
        self.image_size = image_size
        self.architecture_name = architecture_name
