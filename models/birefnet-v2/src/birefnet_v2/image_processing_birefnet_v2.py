"""Image preparation and mask restoration for BiRefNet-V2."""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar, TypeAlias

import cv2
import numpy as np
import torch
from jaxtyping import Float, Shaped
from PIL import Image
from transformers import BaseImageProcessor
from transformers.image_processing_utils import BatchFeature

JSONValue: TypeAlias = (
    str | int | float | bool | None | list["JSONValue"] | dict[str, "JSONValue"]
)


class BiRefNetV2ImageProcessor(BaseImageProcessor):
    """Convert RGB images to normalized model tensors and restore mask sizes."""

    model_input_names: ClassVar[list[str]] = ["pixel_values"]

    def __init__(
        self,
        size: tuple[int, int] = (1024, 1024),
        image_mean: Sequence[float] = (0.485, 0.456, 0.406),
        image_std: Sequence[float] = (0.229, 0.224, 0.225),
        **kwargs: str | int | float | bool | None,
    ) -> None:
        """Initialize image size and channel normalization.

        Args:
            size: Target height and width, both divisible by 32.
            image_mean: Per-channel RGB means.
            image_std: Per-channel RGB standard deviations.
            **kwargs: Additional Transformers image-processor settings.
        """
        super().__init__(**kwargs)
        self.size = tuple(size)
        self.image_mean = tuple(float(value) for value in image_mean)
        self.image_std = tuple(float(value) for value in image_std)

    def preprocess(
        self,
        images: Image.Image
        | Shaped[np.ndarray, "height width channels"]
        | Sequence[Image.Image | Shaped[np.ndarray, "height width channels"]],
        return_tensors: str | None = "pt",
        **kwargs: JSONValue,
    ) -> BatchFeature:
        """Resize and normalize one RGB image or a batch of images.

        Args:
            images: A PIL image, RGB array, or sequence of either.
            return_tensors: Tensor type for the returned batch.
            **kwargs: Accepted for the Transformers image-processor interface.

        Returns:
            A batch feature containing normalized `pixel_values`.
        """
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
            pixels = (
                cv2.resize(
                    np.asarray(rgb),
                    (self.size[1], self.size[0]),
                    interpolation=cv2.INTER_LINEAR,
                ).astype(np.float32)
                / 255.0
            )
            tensor = torch.from_numpy(pixels).permute(2, 0, 1)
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
        """Apply sigmoid and resize masks to their original height and width.

        Args:
            logits: Model mask logits.
            original_sizes: Original image sizes as `(height, width)` pairs.

        Returns:
            One floating-point mask per input image.
        """
        masks = logits.sigmoid()
        return tuple(
            torch.nn.functional.interpolate(
                mask.unsqueeze(0), size=size, mode="bilinear", align_corners=True
            ).squeeze(0)
            for mask, size in zip(masks, original_sizes, strict=True)
        )
