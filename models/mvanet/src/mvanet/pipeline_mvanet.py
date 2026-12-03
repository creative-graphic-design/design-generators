"""Image segmentation pipeline for MVANet."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Never, TypedDict, Unpack, cast

import torch
import torch.nn.functional as F
from jaxtyping import Float, Shaped
from PIL import Image
from torchvision.transforms import functional as tvf
from transformers import Pipeline
from transformers.pipelines.base import GenericTensor
from transformers.utils import ModelOutput

from .image_processing_mvanet import MVANetImageProcessor
from .modeling_mvanet import MVANetModel


class _PipelineOptions(TypedDict):
    """No package-specific pipeline options are accepted."""


class MVANetSegmentation(TypedDict):
    """Full-resolution probability mask and its height-width dimensions."""

    mask: Float[torch.Tensor, "height width"]
    size: tuple[int, int]


@dataclass
class _ModelOutputs(ModelOutput):
    mask: Float[torch.Tensor, "1 1 height width"] | None = None
    original_size: Shaped[torch.Tensor, "width height"] | None = None


class MVANetPipeline(Pipeline):
    """Produce full-resolution segmentation masks for RGB images."""

    model: MVANetModel
    image_processor: MVANetImageProcessor

    def __init__(
        self,
        model: MVANetModel,
        image_processor: MVANetImageProcessor,
        *,
        device: int | torch.device | None = None,
    ) -> None:
        """Initialize the model and its image processor."""
        super().__init__(model=model, image_processor=image_processor, device=device)
        self.model.eval()

    def _sanitize_parameters(
        self, **parameters: Unpack[_PipelineOptions]
    ) -> tuple[dict[str, Never], dict[str, Never], dict[str, Never]]:
        return {}, {}, {}

    def preprocess(
        self,
        input_: Image.Image | GenericTensor,
        **preprocess_parameters: Unpack[_PipelineOptions],
    ) -> dict[str, GenericTensor]:
        """Convert one RGB image to normalized model inputs."""
        del preprocess_parameters
        if not isinstance(input_, Image.Image):
            raise TypeError("MVANetPipeline expects a PIL image")

        image = input_.convert("RGB")
        pixel_values = self.image_processor.preprocess(image)["pixel_values"]
        return {
            "pixel_values": pixel_values.to(self.device),
            "original_size": torch.tensor(image.size),
        }

    def _forward(
        self,
        input_tensors: dict[str, GenericTensor],
        **forward_parameters: Unpack[_PipelineOptions],
    ) -> ModelOutput:
        del forward_parameters
        values = cast(torch.Tensor, input_tensors["pixel_values"])
        predictions = []
        for flip in (False, True):
            for scale in (0.75, 1.0, 1.125):
                augmented = values.flip(-1) if flip else values
                if scale != 1.0:
                    size = (
                        int(values.shape[-2] * scale),
                        int(values.shape[-1] * scale),
                    )
                    augmented = F.interpolate(
                        augmented, size=size, mode="bilinear", align_corners=False
                    )

                logits = self.model(pixel_values=augmented).logits
                if scale != 1.0:
                    size = (
                        int(logits.shape[-2] / scale),
                        int(logits.shape[-1] / scale),
                    )
                    logits = F.interpolate(
                        logits, size=size, mode="bilinear", align_corners=False
                    )

                if flip:
                    logits = logits.flip(-1)

                predictions.append(logits)

        return _ModelOutputs(
            mask=torch.stack(predictions).mean(dim=0).sigmoid(),
            original_size=cast(torch.Tensor, input_tensors["original_size"]),
        )

    def postprocess(
        self,
        model_outputs: ModelOutput,
        **postprocess_parameters: Unpack[_PipelineOptions],
    ) -> MVANetSegmentation:
        """Resize probabilities to the input dimensions using the released output path."""
        del postprocess_parameters
        if not isinstance(model_outputs, ModelOutput):
            raise TypeError("MVANetPipeline received an unexpected model output")

        mask_tensor = cast(
            Float[torch.Tensor, "1 1 height width"] | None,
            model_outputs.get("mask"),
        )
        size_tensor = cast(
            Shaped[torch.Tensor, "width height"] | None,
            model_outputs.get("original_size"),
        )
        if mask_tensor is None or size_tensor is None:
            raise ValueError("MVANetPipeline output is missing required tensors")

        width, height = (int(value) for value in size_tensor.tolist())
        mask = mask_tensor[0]
        image = tvf.to_pil_image(mask.cpu()).resize(
            (width, height), Image.Resampling.BILINEAR
        )
        return {"mask": tvf.to_tensor(image)[0], "size": (height, width)}
