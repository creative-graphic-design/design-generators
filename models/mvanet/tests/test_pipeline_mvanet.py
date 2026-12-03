"""Tests for MVANet segmentation pipeline behavior."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from mvanet import MVANetImageProcessor, MVANetPipeline
from mvanet.pipeline_mvanet import _ModelOutputs
from PIL import Image
from torch import nn
from transformers import Pipeline


class FakeModel(nn.Module):
    """Return the first image channel as deterministic logits."""

    def __init__(self) -> None:
        super().__init__()
        self.inputs: list[torch.Tensor] = []

    def forward(self, *, pixel_values: torch.Tensor) -> SimpleNamespace:
        self.inputs.append(pixel_values.detach().clone())
        return SimpleNamespace(logits=pixel_values[:, :1])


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

    assert inputs["pixel_values"].shape == (1, 3, 16, 16)
    assert inputs["original_size"].tolist() == [7, 5]
    assert outputs["mask"].shape == (1, 1, 16, 16)
    assert [values.shape[-2:] for values in pipeline.model.inputs] == [
        (12, 12),
        (16, 16),
        (18, 18),
        (12, 12),
        (16, 16),
        (18, 18),
    ]
    assert torch.equal(pipeline.model.inputs[4], inputs["pixel_values"].flip(-1))
    assert result["mask"].shape == (5, 7)
    assert result["size"] == (5, 7)
    assert torch.all((result["mask"] >= 0) & (result["mask"] <= 1))


def test_pipeline_constructor_sets_model_to_eval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def init_pipeline(
        pipeline: Pipeline,
        *,
        model: FakeModel,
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
        make_pipeline().postprocess({"mask": torch.zeros(1)})  # type: ignore[arg-type]


def test_pipeline_rejects_missing_postprocess_tensors() -> None:
    with pytest.raises(ValueError, match="missing required tensors"):
        make_pipeline().postprocess(_ModelOutputs())
