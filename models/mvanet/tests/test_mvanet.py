"""Unit tests for MVANet serialization and preprocessing."""

from pathlib import Path

import pytest
import torch
from huggingface_hub.errors import StrictDataclassClassValidationError
from mvanet import MVANetConfig, MVANetImageProcessor, MVANetModel
from PIL import Image
from transformers import PreTrainedModel


def small_model_config() -> MVANetConfig:
    """Return an actual compact Swin and MVANet configuration for CPU tests."""
    return MVANetConfig(
        input_size=128,
        swin_architecture="swin_tiny_patch4_window7_224",
        swin_embed_dim=8,
        swin_depths=(1, 1, 1, 1),
        swin_num_heads=(1, 2, 4, 8),
        swin_window_size=2,
        embedding_dim=8,
        mclm_pool_ratios=(1, 1, 1),
        mcrm_pool_ratios=(1, 1, 1),
    )


def test_config_uses_transformers_serialization_contract() -> None:
    assert MVANetConfig.model_type == "mvanet"
    assert MVANetConfig().auto_map["AutoModel"] == "modeling_mvanet.MVANetModel"
    assert issubclass(MVANetModel, PreTrainedModel)


def test_config_rejects_unsupported_input_size() -> None:
    with pytest.raises(StrictDataclassClassValidationError, match="at least 128"):
        MVANetConfig(input_size=64)


def test_config_rejects_unsupported_embedding_dim() -> None:
    with pytest.raises(StrictDataclassClassValidationError, match="positive even"):
        MVANetConfig(embedding_dim=7)


def test_model_forward_and_save_pretrained_round_trip(
    tmp_path: Path,
) -> None:
    torch.manual_seed(1729)
    model = MVANetModel(small_model_config()).eval()
    pixel_values = torch.randn(1, 3, 128, 128)

    with torch.inference_mode():
        expected = model(pixel_values=pixel_values).logits
    model.save_pretrained(tmp_path, safe_serialization=True)
    loaded = MVANetModel.from_pretrained(tmp_path).eval()

    with torch.inference_mode():
        actual = loaded(pixel_values=pixel_values).logits

    assert expected.shape == (1, 1, 128, 128)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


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
