"""Image and mask preprocessing for LaMa inpainting."""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

import numpy as np
import torch
from jaxtyping import Float, Shaped
from PIL import Image
from transformers import BaseImageProcessor
from transformers.image_processing_utils import BatchFeature


class LamaImageProcessor(BaseImageProcessor):
    """Convert RGB images and binary masks to padded float tensors."""

    model_input_names: ClassVar[list[str]] = ["pixel_values", "mask"]

    def __init__(self, modulo: int = 8, **kwargs: str | float | bool | None) -> None:
        """Initialize symmetric padding to a multiple of ``modulo``."""
        if modulo < 1:
            raise ValueError("modulo must be positive")

        super().__init__(**kwargs)
        self.modulo = modulo

    def preprocess(
        self,
        images: Image.Image
        | Shaped[np.ndarray, "height width 3"]
        | Sequence[Image.Image | Shaped[np.ndarray, "height width 3"]],
        masks: Image.Image
        | Shaped[np.ndarray, "height width"]
        | Shaped[np.ndarray, "height width 1"]
        | Sequence[
            Image.Image
            | Shaped[np.ndarray, "height width"]
            | Shaped[np.ndarray, "height width 1"]
        ],
        *,
        return_tensors: str = "pt",
    ) -> BatchFeature:
        """Prepare image and mask batches using the reference RGB scaling.

        Args:
            images: RGB PIL images or HWC NumPy arrays in the range 0..255 or 0..1.
            masks: Grayscale masks; every nonzero pixel is treated as masked.
            return_tensors: Only PyTorch tensors are supported.

        Returns:
            Padded ``pixel_values``, binary ``mask``, and original ``image_sizes``.

        Raises:
            ValueError: If batch sizes or image and mask dimensions differ.
        """
        if return_tensors != "pt":
            raise ValueError("LamaImageProcessor supports return_tensors='pt'")

        image_rows = _as_batch(images)
        mask_rows = _as_batch(masks)
        if len(image_rows) != len(mask_rows):
            raise ValueError("image and mask batch sizes must match")

        pixels: list[Float[torch.Tensor, "3 height width"]] = []
        binary_masks: list[Float[torch.Tensor, "1 height width"]] = []
        sizes: list[tuple[int, int]] = []
        for image, mask in zip(image_rows, mask_rows, strict=True):
            image_array = _rgb_array(image)
            mask_array = _mask_array(mask)
            height, width = image_array.shape[:2]
            if mask_array.shape != (height, width):
                raise ValueError("each mask must match its image dimensions")

            padded_height = _ceil_modulo(height, self.modulo)
            padded_width = _ceil_modulo(width, self.modulo)
            pad = ((0, padded_height - height), (0, padded_width - width))
            image_array = np.pad(image_array, (*pad, (0, 0)), mode="symmetric")
            mask_array = np.pad(mask_array, pad, mode="symmetric")
            sizes.append((height, width))
            pixels.append(torch.from_numpy(image_array.transpose(2, 0, 1).copy()))
            binary_masks.append(torch.from_numpy(mask_array[None].copy()))

        if len({tuple(row.shape[-2:]) for row in pixels}) != 1:
            raise ValueError("batched images must have matching padded dimensions")

        return BatchFeature(
            {
                "pixel_values": torch.stack(pixels).float(),
                "mask": torch.stack(binary_masks).float(),
                "image_sizes": torch.tensor(sizes, dtype=torch.long),
            }
        )


def _as_batch(
    value: Image.Image
    | Shaped[np.ndarray, "height width 3"]
    | Shaped[np.ndarray, "height width"]
    | Shaped[np.ndarray, "height width 1"]
    | Sequence[
        Image.Image
        | Shaped[np.ndarray, "height width 3"]
        | Shaped[np.ndarray, "height width"]
        | Shaped[np.ndarray, "height width 1"]
    ],
) -> list[
    Image.Image
    | Shaped[np.ndarray, "height width 3"]
    | Shaped[np.ndarray, "height width"]
    | Shaped[np.ndarray, "height width 1"]
]:
    if isinstance(value, (Image.Image, np.ndarray)):
        return [value]

    return list(value)


def _rgb_array(
    image: Image.Image | Shaped[np.ndarray, "height width 3"],
) -> Float[np.ndarray, "height width 3"]:
    array = np.asarray(
        image.convert("RGB") if isinstance(image, Image.Image) else image
    )
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError("images must have three RGB channels")

    if np.issubdtype(array.dtype, np.integer):
        array = array.astype(np.float32) / 255
    else:
        array = array.astype(np.float32)
        if array.max(initial=0) > 1:
            array /= 255

    return array


def _mask_array(
    mask: Image.Image
    | Shaped[np.ndarray, "height width"]
    | Shaped[np.ndarray, "height width 1"],
) -> Float[np.ndarray, "height width"]:
    array = np.asarray(mask.convert("L") if isinstance(mask, Image.Image) else mask)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]

    if array.ndim != 2:
        raise ValueError("masks must be grayscale images")

    return np.asarray(array > 0, dtype=np.float32)


def _ceil_modulo(value: int, modulo: int) -> int:
    return ((value + modulo - 1) // modulo) * modulo
