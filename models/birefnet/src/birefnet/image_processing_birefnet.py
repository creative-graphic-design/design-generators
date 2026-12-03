"""Image preparation for BiRefNet."""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

import cv2
import numpy as np
import torch
from jaxtyping import Float, Shaped
from PIL import Image
from transformers import BaseImageProcessor
from transformers.image_processing_utils import BatchFeature


class BiRefNetImageProcessor(BaseImageProcessor):
    """Convert RGB images to normalized square model tensors."""

    model_input_names: ClassVar[list[str]] = ["pixel_values"]

    def __init__(
        self,
        size: int | tuple[int, int] = (1024, 1024),
        image_mean: Sequence[float] = (0.485, 0.456, 0.406),
        image_std: Sequence[float] = (0.229, 0.224, 0.225),
        **kwargs: str | float | bool | None,
    ) -> None:
        """Initialize resize and normalization settings."""
        super().__init__(**kwargs)
        self.size: tuple[int, int] = (
            (size, size) if isinstance(size, int) else tuple(size)
        )
        self.image_mean = tuple(float(value) for value in image_mean)
        self.image_std = tuple(float(value) for value in image_std)

    def preprocess(
        self,
        images: Image.Image
        | Shaped[np.ndarray, "height width channels"]
        | Sequence[Image.Image | Shaped[np.ndarray, "height width channels"]],
        return_tensors: str | None = "pt",
        **kwargs: str | float | bool | None,
    ) -> BatchFeature:
        """Resize, normalize, and batch RGB images."""
        _ = kwargs
        batch = (
            [images] if isinstance(images, (Image.Image, np.ndarray)) else list(images)
        )
        values = []
        for image in batch:
            rgb = (
                image.convert("RGB")
                if isinstance(image, Image.Image)
                else Image.fromarray(image).convert("RGB")
            )
            # The reference resizes decoded RGB pixels with OpenCV INTER_LINEAR.
            array = (
                cv2.resize(
                    np.asarray(rgb),
                    (self.size[1], self.size[0]),
                    interpolation=cv2.INTER_LINEAR,
                ).astype(np.float32)
                / 255.0
            )
            tensor = torch.from_numpy(array).permute(2, 0, 1)
            mean = torch.tensor(self.image_mean, dtype=tensor.dtype)[:, None, None]
            std = torch.tensor(self.image_std, dtype=tensor.dtype)[:, None, None]
            values.append((tensor - mean) / std)

        return BatchFeature(
            data={"pixel_values": torch.stack(values)}, tensor_type=return_tensors
        )

    def post_process_masks(
        self,
        logits: Float[torch.Tensor, "batch 1 height width"],
        original_sizes: Sequence[tuple[int, int]],
    ) -> tuple[Float[torch.Tensor, "1 height width"], ...]:
        """Resize sigmoid masks back to each input image's height and width."""
        masks = logits.sigmoid()
        return tuple(
            torch.nn.functional.interpolate(
                mask.unsqueeze(0), size=size, mode="bilinear", align_corners=True
            ).squeeze(0)
            for mask, size in zip(masks, original_sizes, strict=True)
        )
