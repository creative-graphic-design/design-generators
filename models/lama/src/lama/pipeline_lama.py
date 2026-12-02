"""Callable image inpainting interface for LaMa."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from jaxtyping import Float, Shaped
from PIL import Image
from transformers.utils import ModelOutput

from .image_processing_lama import LamaImageProcessor
from .modeling_lama import LamaModel


@dataclass
class LamaPipelineOutput(ModelOutput):
    """Completed RGB image tensor in the input image's original size."""

    images: Float[torch.Tensor, "3 height width"] | None = None


class LamaPipeline:
    """Load converted weights and complete masked regions in RGB images."""

    def __init__(self, model: LamaModel, image_processor: LamaImageProcessor) -> None:
        """Initialize the model and its image processor."""
        self.model = model
        self.image_processor = image_processor
        self.model.eval()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path,
        *,
        device: str | torch.device = "cpu",
        local_files_only: bool = False,
    ) -> LamaPipeline:
        """Load a saved model and processor directory or Hub repository."""
        model = LamaModel.from_pretrained(
            pretrained_model_name_or_path,
            local_files_only=local_files_only,
        )
        processor = LamaImageProcessor.from_pretrained(
            pretrained_model_name_or_path,
            local_files_only=local_files_only,
        )
        model.to(device)
        model.eval()
        return cls(model, processor)

    def save_pretrained(self, save_directory: str | Path) -> None:
        """Save model weights and image processor metadata together."""
        self.model.save_pretrained(save_directory)
        self.image_processor.save_pretrained(save_directory)

    def to(self, device: str | torch.device) -> LamaPipeline:
        """Move model weights to a device and return this pipeline."""
        self.model.to(device)
        return self

    def __call__(
        self,
        image: Image.Image | Shaped[np.ndarray, "height width 3"],
        mask: Image.Image
        | Shaped[np.ndarray, "height width"]
        | Shaped[np.ndarray, "height width 1"],
    ) -> LamaPipelineOutput:
        """Complete masked pixels while preserving unmasked RGB pixels.

        Args:
            image: RGB PIL image or HWC NumPy array.
            mask: Grayscale mask where nonzero pixels are filled.

        Returns:
            Completed RGB image tensor with shape ``(3, height, width)``.
        """
        batch = self.image_processor.preprocess(image, mask)
        device = next(self.model.parameters()).device
        pixel_values = batch["pixel_values"].to(device)
        binary_mask = batch["mask"].to(device)

        with torch.inference_mode():
            prediction = self.model(
                torch.cat((pixel_values * (1 - binary_mask), binary_mask), dim=1)
            ).predicted_image

        if prediction is None:
            raise RuntimeError("LaMa returned no image prediction")

        height, width = (int(value) for value in batch["image_sizes"][0])
        completed = binary_mask * prediction + (1 - binary_mask) * pixel_values
        return LamaPipelineOutput(images=completed[0, :, :height, :width])
