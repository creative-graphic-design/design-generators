"""Unit tests for MVANet serialization and preprocessing."""

import torch
from mvanet import MVANetConfig, MVANetImageProcessor, MVANetModel
from PIL import Image
from transformers import PreTrainedModel


def test_config_uses_transformers_serialization_contract() -> None:
    assert MVANetConfig.model_type == "mvanet"
    assert MVANetConfig().auto_map["AutoModel"] == "modeling_mvanet.MVANetModel"
    assert issubclass(MVANetModel, PreTrainedModel)


def test_image_processor_resizes_and_normalizes_rgb() -> None:
    image = Image.new("RGB", (20, 10), (255, 0, 0))
    result = MVANetImageProcessor(input_size=32)(image)["pixel_values"]

    assert result.shape == (1, 3, 32, 32)
    assert torch.allclose(
        result[0, :, 0, 0], torch.tensor([2.2489, -2.0357, -1.8044]), atol=1e-3
    )
