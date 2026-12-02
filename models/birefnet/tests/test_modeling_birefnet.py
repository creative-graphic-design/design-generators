from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from birefnet import modeling_birefnet as modeling
from birefnet.modeling_birefnet import (
    ASPPDeformable,
    BasicDecoderBlock,
    BasicLateralBlock,
    BiRefNetDecoder,
    BiRefNetModel,
    DeformableBranch,
    DeformableConv2d,
    SimpleConvs,
)
from torch import nn


def _install_fast_deformable_convolution(monkeypatch) -> None:
    def fake_deform_conv2d(
        value: torch.Tensor,
        offsets: torch.Tensor,
        weight: torch.Tensor,
        *,
        padding: tuple[int, int],
        mask: torch.Tensor,
    ) -> torch.Tensor:
        assert offsets.shape[0] == value.shape[0]
        assert mask.shape[0] == value.shape[0]
        return F.conv2d(value, weight, padding=padding)

    monkeypatch.setattr(modeling, "deform_conv2d", fake_deform_conv2d)


def test_deformable_convolution_and_branch_forward(monkeypatch) -> None:
    _install_fast_deformable_convolution(monkeypatch)
    value = torch.randn(2, 2, 8, 8)
    conv = DeformableConv2d(2, 3, 3)
    branch = DeformableBranch(2, 3, 1).eval()

    projected = conv(value)
    activated = branch(value)

    assert projected.shape == (2, 3, 8, 8)
    assert activated.shape == (2, 3, 8, 8)
    assert torch.all(activated >= 0)


def test_aspp_and_basic_decoder_block_forward(monkeypatch) -> None:
    _install_fast_deformable_convolution(monkeypatch)
    value = torch.randn(2, 2, 8, 8)
    aspp = ASPPDeformable(2, output_channels=4).eval()
    decoder = BasicDecoderBlock(2, 3).eval()

    assert aspp(value).shape == (2, 4, 8, 8)
    assert decoder(value).shape == (2, 3, 8, 8)


def test_simple_convolution_and_lateral_projection_forward() -> None:
    value = torch.randn(2, 3, 8, 8)

    assert SimpleConvs(3, 5)(value).shape == (2, 5, 8, 8)
    assert BasicLateralBlock(3, 7)(value).shape == (2, 7, 8, 8)


class _FeatureBlock(nn.Module):
    def __init__(self, output_channels: int) -> None:
        super().__init__()
        self.output_channels = output_channels

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value.new_ones(
            value.shape[0], self.output_channels, value.shape[-2], value.shape[-1]
        )


class _PatchProjection(nn.Module):
    def __init__(self, output_channels: int) -> None:
        super().__init__()
        self.output_channels = output_channels

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value.new_ones(
            value.shape[0], self.output_channels, value.shape[-2], value.shape[-1]
        )


def test_decoder_forward_merges_patch_features_and_gdt_gates() -> None:
    decoder = BiRefNetDecoder((64, 32, 16, 8)).eval()
    for name, channels in (
        ("ipt_blk5", 8),
        ("ipt_blk4", 8),
        ("ipt_blk3", 2),
        ("ipt_blk2", 2),
        ("ipt_blk1", 1),
    ):
        setattr(decoder, name, _PatchProjection(channels))
    for name, channels in (
        ("decoder_block4", 32),
        ("decoder_block3", 16),
        ("decoder_block2", 8),
        ("decoder_block1", 4),
    ):
        setattr(decoder, name, _FeatureBlock(channels))
    gated: list[str] = []
    for suffix in ("4", "3", "2"):
        getattr(decoder, f"gdt_convs_attn_{suffix}").register_forward_hook(
            lambda _module, _inputs, _output, suffix=suffix: gated.append(suffix)
        )

    image = torch.randn(1, 3, 32, 32)
    stages = (
        torch.randn(1, 8, 8, 8),
        torch.randn(1, 16, 4, 4),
        torch.randn(1, 32, 2, 2),
        torch.randn(1, 64, 1, 1),
    )
    logits = decoder(image, stages, torch.randn(1, 64, 1, 1))

    assert logits.shape == (1, 1, 32, 32)
    assert gated == ["4", "3", "2"]


class _TinyBackbone(nn.Module):
    def __init__(self, *_args, **_kwargs) -> None:
        super().__init__()
        self.model = SimpleNamespace(num_features=8)

    def forward(
        self, value: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        batch, _, height, width = value.shape
        sizes = (
            (max(1, height // 2), max(1, width // 2)),
            (max(1, height // 4), max(1, width // 4)),
            (max(1, height // 8), max(1, width // 8)),
            (max(1, height // 16), max(1, width // 16)),
        )
        stages = tuple(
            value.new_ones(batch, channels, size[0], size[1])
            for channels, size in zip((2, 4, 8, 16), sizes, strict=True)
        )
        return value.new_zeros(batch, 1, 16), stages


class _TinyOutputDecoder(nn.Module):
    def __init__(self, *_args, **_kwargs) -> None:
        super().__init__()

    def forward(
        self,
        image: torch.Tensor,
        _stages: tuple[torch.Tensor, ...],
        _deepest: torch.Tensor,
    ) -> torch.Tensor:
        return image[:, :1]


class _TinySqueeze(nn.Module):
    def __init__(self, _input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.output_channels = output_channels

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value.new_zeros(
            value.shape[0], self.output_channels, value.shape[-2], value.shape[-1]
        )


def test_model_initialization_and_forward_returns_output_and_tuple(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(modeling, "TimmSwinBackbone", _TinyBackbone)
    monkeypatch.setattr(modeling, "BasicDecoderBlock", _TinySqueeze)
    monkeypatch.setattr(modeling, "BiRefNetDecoder", _TinyOutputDecoder)
    model = BiRefNetModel(modeling.BiRefNetConfig(image_size=(16, 16)))
    image = torch.randn(2, 3, 16, 16)

    output = model(image)
    tuple_output = model(image, return_dict=False)

    assert output.logits.shape == (2, 1, 16, 16)
    assert tuple_output[0].shape == (2, 1, 16, 16)
