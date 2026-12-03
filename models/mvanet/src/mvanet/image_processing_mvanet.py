"""Image preprocessing for MVANet."""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar, TypeAlias

import torch
from jaxtyping import Float
from PIL import Image
from torchvision.transforms import functional as tvf
from transformers import BaseImageProcessor

JSONValue: TypeAlias = (
    str | int | float | bool | None | list["JSONValue"] | dict[str, "JSONValue"]
)


class MVANetImageProcessor(BaseImageProcessor):
    """Resize RGB images and apply the reference ImageNet normalization."""

    model_input_names: ClassVar[list[str]] = ["pixel_values"]

    def __init__(self, input_size: int = 1024, **kwargs: JSONValue) -> None:
        """Set the square model input size."""
        super().__init__(**kwargs)
        self.input_size = input_size
        self.auto_map = {
            "AutoImageProcessor": "image_processing_mvanet.MVANetImageProcessor"
        }

    def preprocess(
        self,
        images: Image.Image | Sequence[Image.Image],
        **kwargs: JSONValue,
    ) -> dict[str, Float[torch.Tensor, "batch 3 height width"]]:
        """Convert one or more images to normalized model tensors."""
        image_list = [images] if isinstance(images, Image.Image) else list(images)
        tensors = []
        for image in image_list:
            rgb = image.convert("RGB").resize(
                (self.input_size, self.input_size), Image.Resampling.BILINEAR
            )
            tensor = tvf.to_tensor(rgb)
            tensors.append(
                tvf.normalize(tensor, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            )

        return {"pixel_values": torch.stack(tensors)}
