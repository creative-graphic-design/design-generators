"""Configuration for BiRefNet-V2 segmentation models."""

from __future__ import annotations

from os import PathLike
from typing import TypeAlias

import torch
from transformers import PretrainedConfig

ConfigValue: TypeAlias = (
    str
    | int
    | float
    | bool
    | None
    | list["ConfigValue"]
    | dict[str, "ConfigValue"]
    | torch.dtype
    | PathLike[str]
    | tuple["ConfigValue", ...]
    | PretrainedConfig
)


class BiRefNetV2Config(PretrainedConfig):
    """Store the DINOv3 backbone, decoder geometry, and input image size."""

    model_type = "birefnet-v2"

    def __init__(
        self,
        image_size: tuple[int, int] = (1024, 1024),
        backbone_name: str = "vit_large_patch16_dinov3.lvd1689m",
        backbone_channels: int = 1024,
        backbone_out_indices: tuple[int, int, int, int] = (5, 11, 17, 23),
        decoder_channels: tuple[int, int, int, int] = (1536, 768, 384, 192),
        decoder_inter_channels: int = 64,
        inward_reference_channels: int = 96,
        patch_overlap: float = 0.2,
        sgg_window_size: int = 16,
        **kwargs: ConfigValue,
    ) -> None:
        """Initialize a checkpoint-specific segmentation configuration.

        Args:
            image_size: Height and width used by the model, both divisible by 32.
            backbone_name: Registered timm DINOv3 model name.
            backbone_channels: Width of each DINOv3 feature map.
            backbone_out_indices: DINOv3 blocks returned as the four feature maps.
            decoder_channels: Pyramid-neck output widths from deepest to shallowest.
            decoder_inter_channels: Internal convolution width of decoder blocks.
            inward_reference_channels: Width of each image-detail reference.
            patch_overlap: Detail patch border as a fraction of the patch width.
            sgg_window_size: Window width used by the semantic detail gates.
            **kwargs: Additional Transformers configuration values.
        """
        super().__init__()

        for name, value in kwargs.items():
            setattr(self, name, value)

        self.image_size = tuple(image_size)
        self.backbone_name = backbone_name
        self.backbone_channels = backbone_channels
        self.backbone_out_indices = tuple(backbone_out_indices)
        self.decoder_channels = tuple(decoder_channels)
        self.decoder_inter_channels = decoder_inter_channels
        self.inward_reference_channels = inward_reference_channels
        self.patch_overlap = patch_overlap
        self.sgg_window_size = sgg_window_size
