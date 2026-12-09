"""Image preparation and mask restoration for BiRefNet-V2."""

from __future__ import annotations

from typing import ClassVar

from birefnet.image_processing_birefnet import BiRefNetImageProcessor


class BiRefNetV2ImageProcessor(BiRefNetImageProcessor):
    """BiRefNet-V2 processor with its own serialized class name."""

    model_input_names: ClassVar[list[str]] = ["pixel_values"]
