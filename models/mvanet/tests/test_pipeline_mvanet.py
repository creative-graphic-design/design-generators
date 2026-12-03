"""Tests for MVANet segmentation pipeline behavior."""

from __future__ import annotations

from typing import cast

import pytest
import torch
from jaxtyping import Float, Shaped
from mvanet import MVANetImageProcessor, MVANetModel, MVANetPipeline
from mvanet.modeling_mvanet import MVANetOutput
from mvanet.pipeline_mvanet import _ModelOutputs
from PIL import Image
from torch import nn
from transformers import Pipeline
from transformers.utils import ModelOutput


class FakeModel(MVANetModel):
    """Return the first image channel as deterministic logits."""

    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.inputs: list[Float[torch.Tensor, "batch 3 height width"]] = []

    def forward(
        self, pixel_values: Float[torch.Tensor, "batch 3 height width"]
    ) -> MVANetOutput:
        self.inputs.append(pixel_values.detach().clone())
        return MVANetOutput(logits=pixel_values[:, :1])


def make_pipeline() -> MVANetPipeline:
    pipeline = object.__new__(MVANetPipeline)
    pipeline.model = FakeModel()
    pipeline.image_processor = MVANetImageProcessor(input_size=16)
    pipeline.device = torch.device("cpu")
    return pipeline


def test_pipeline_preprocess_forward_and_postprocess() -> None:
    pipeline = make_pipeline()
    image = Image.new("L", (7, 5), 128)

    inputs = pipeline.preprocess(image)
    outputs = pipeline._forward(inputs)
    result = pipeline.postprocess(outputs)
    pixel_values = cast(Float[torch.Tensor, "1 3 height width"], inputs["pixel_values"])
    original_size = cast(Shaped[torch.Tensor, "2"], inputs["original_size"])
    model_outputs = cast(_ModelOutputs, outputs)
    model = cast(FakeModel, pipeline.model)

    assert pixel_values.shape == (1, 3, 16, 16)
    assert original_size.tolist() == [7, 5]
    assert model_outputs.mask is not None
    assert model_outputs.mask.shape == (1, 1, 16, 16)
    assert [values.shape[-2:] for values in model.inputs] == [
        (12, 12),
        (16, 16),
        (18, 18),
        (12, 12),
        (16, 16),
        (18, 18),
    ]
    assert torch.equal(model.inputs[4], pixel_values.flip(-1))
    assert result["mask"].shape == (5, 7)
    assert result["size"] == (5, 7)
    assert torch.all((result["mask"] >= 0) & (result["mask"] <= 1))


def test_pipeline_constructor_sets_model_to_eval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def init_pipeline(
        pipeline: MVANetPipeline,
        model: MVANetModel,
        *,
        image_processor: MVANetImageProcessor,
        device: torch.device,
    ) -> None:
        pipeline.model = model
        pipeline.image_processor = image_processor
        pipeline.device = device

    monkeypatch.setattr(Pipeline, "__init__", init_pipeline)
    model = FakeModel().train()

    pipeline = MVANetPipeline(
        model=model,
        image_processor=MVANetImageProcessor(input_size=16),
        device=torch.device("cpu"),
    )

    assert pipeline.model.training is False


def test_pipeline_rejects_non_image_preprocess_input() -> None:
    with pytest.raises(TypeError, match="PIL image"):
        make_pipeline().preprocess(torch.zeros(3, 16, 16))


def test_pipeline_rejects_invalid_postprocess_output() -> None:
    with pytest.raises(TypeError, match="unexpected model output"):
        make_pipeline().postprocess(cast(ModelOutput, {"mask": torch.zeros(1)}))


def test_pipeline_rejects_missing_postprocess_tensors() -> None:
    with pytest.raises(ValueError, match="missing required tensors"):
        make_pipeline().postprocess(_ModelOutputs())
