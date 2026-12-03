"""Unit tests for MVANet serialization and preprocessing."""

from pathlib import Path

import pytest
import torch
from mvanet import MVANetConfig, MVANetImageProcessor, MVANetModel, modeling_mvanet
from PIL import Image
from torch import nn
from transformers import PreTrainedModel


class TinyCore(nn.Module):
    """Small deterministic core for public model forward and serialization tests."""

    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Conv2d(3, 1, kernel_size=1)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.projection(pixel_values)


def test_config_uses_transformers_serialization_contract() -> None:
    assert MVANetConfig.model_type == "mvanet"
    assert MVANetConfig().auto_map["AutoModel"] == "modeling_mvanet.MVANetModel"
    assert issubclass(MVANetModel, PreTrainedModel)


def test_config_rejects_unsupported_input_size() -> None:
    with pytest.raises(ValueError, match="1024-pixel"):
        MVANetConfig(input_size=512)


def test_model_forward_and_save_pretrained_round_trip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(modeling_mvanet, "MVANetCore", TinyCore)
    model = MVANetModel(MVANetConfig()).eval()
    pixel_values = torch.randn(1, 3, 8, 8)

    expected = model(pixel_values=pixel_values).logits
    model.save_pretrained(tmp_path, safe_serialization=True)
    loaded = MVANetModel.from_pretrained(tmp_path).eval()

    assert expected.shape == (1, 1, 8, 8)
    assert torch.equal(loaded(pixel_values=pixel_values).logits, expected)


def test_image_processor_resizes_and_normalizes_rgb() -> None:
    image = Image.new("RGB", (20, 10), (255, 0, 0))
    result = MVANetImageProcessor(input_size=32)(image)["pixel_values"]

    assert result.shape == (1, 3, 32, 32)
    assert torch.allclose(
        result[0, :, 0, 0], torch.tensor([2.2489, -2.0357, -1.8044]), atol=1e-3
    )


def test_image_processor_batches_images() -> None:
    images = (Image.new("RGB", (20, 10)), Image.new("L", (10, 20)))
    result = MVANetImageProcessor(input_size=16).preprocess(images)["pixel_values"]

    assert result.shape == (2, 3, 16, 16)
