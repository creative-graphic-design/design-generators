import builtins
import sys
from collections.abc import Mapping, Sequence
from types import ModuleType
from typing import cast

import pytest
import torch
import torch.nn.functional as F
from laygen.nn.swin_transformer import (
    TimmSwinBackbone,
    _reference_order_attention,
    convert_swin_state_dict,
)
from torch import nn


class FakeWindowAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fused_attn = False
        self.initialized = 0
        self.masks: list[torch.Tensor | None] = []
        self.windows: list[torch.Tensor] = []

    def _init_buffers(self) -> None:
        self.initialized += 1

    def forward(
        self, windows: torch.Tensor, *, mask: torch.Tensor | None
    ) -> torch.Tensor:
        self.masks.append(mask)
        self.windows.append(windows.clone())
        return windows


class FakeSwinBlock(nn.Module):
    def __init__(
        self,
        *,
        shift_size: tuple[int, int],
        attention_mask: torch.Tensor | None,
    ) -> None:
        super().__init__()
        self.window_size = (2, 2)
        self.window_area = 4
        self.shift_size = shift_size
        self.attn = FakeWindowAttention()
        self.attention_mask = attention_mask

    def get_attn_mask(self, _value: torch.Tensor) -> torch.Tensor | None:
        return self.attention_mask


def _window_partition(value: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    batch, height, width, channels = value.shape
    window_h, window_w = size
    return (
        value.view(
            batch,
            height // window_h,
            window_h,
            width // window_w,
            window_w,
            channels,
        )
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(-1, window_h, window_w, channels)
    )


def _window_reverse(
    windows: torch.Tensor, size: tuple[int, int], height: int, width: int
) -> torch.Tensor:
    window_h, window_w = size
    batch = windows.shape[0] // (height * width // (window_h * window_w))
    return (
        windows.view(
            batch,
            height // window_h,
            width // window_w,
            window_h,
            window_w,
            -1,
        )
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(batch, height, width, -1)
    )


def _install_fake_timm(
    monkeypatch: pytest.MonkeyPatch,
    create_model: object,
) -> None:
    timm = ModuleType("timm")
    timm.__path__ = []  # type: ignore[attr-defined]
    vars(timm)["create_model"] = create_model
    models = ModuleType("timm.models")
    models.__path__ = []  # type: ignore[attr-defined]
    swin = ModuleType("timm.models.swin_transformer")
    vars(swin)["window_partition"] = _window_partition
    vars(swin)["window_reverse"] = _window_reverse
    monkeypatch.setitem(sys.modules, "timm", timm)
    monkeypatch.setitem(sys.modules, "timm.models", models)
    monkeypatch.setitem(sys.modules, "timm.models.swin_transformer", swin)


def test_convert_swin_state_dict_maps_stage_and_final_norm_keys() -> None:
    reduction = torch.ones(1)
    norm = torch.ones(1)
    block = torch.ones(1)

    converted = convert_swin_state_dict(
        {
            "backbone.layers.2.downsample.reduction.weight": reduction,
            "backbone.norm3.bias": norm,
            "backbone.layers.0.blocks.0.norm1.weight": block,
            "other.weight": torch.zeros(1),
        },
        prefix="backbone.",
    )

    assert converted == {
        "layers.3.downsample.reduction.weight": reduction,
        "norm.bias": norm,
        "layers.0.blocks.0.norm1.weight": block,
    }
    assert convert_swin_state_dict({"norm3.weight": norm}) == {"norm.weight": norm}


def test_reference_attention_pads_shifts_reverses_and_crops_with_source_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_timm(monkeypatch, create_model=lambda *_args, **_kwargs: None)
    source_mask = torch.tensor([[[0.0, -100.0], [-100.0, 0.0]]])
    block = FakeSwinBlock(shift_size=(1, 1), attention_mask=source_mask)
    value = torch.arange(9, dtype=torch.float32).view(1, 3, 3, 1)

    result = _reference_order_attention(block, value, mask_value=-torch.inf)

    assert torch.equal(result, value)
    assert result.is_contiguous()
    mask = block.attn.masks[0]
    assert mask is not None
    assert torch.equal(mask, torch.tensor([[[0.0, -torch.inf], [-torch.inf, 0.0]]]))


def test_reference_attention_assigns_non_divisible_boundary_windows_after_padding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_timm(monkeypatch, create_model=lambda *_args, **_kwargs: None)
    block = FakeSwinBlock(shift_size=(1, 1), attention_mask=None)
    value = torch.arange(12, dtype=torch.float32).view(1, 3, 4, 1)

    _reference_order_attention(block, value, mask_value=-torch.inf)

    padded = F.pad(value, (0, 0, 0, 0, 0, 1))
    source_order = _window_partition(
        torch.roll(padded, (-1, -1), (1, 2)), (2, 2)
    ).reshape(-1, 4, 1)
    timm_order = torch.roll(value, (-1, -1), (1, 2))
    timm_order = F.pad(timm_order, (0, 0, 0, 0, 0, 1))
    timm_order_windows = _window_partition(timm_order, (2, 2)).reshape(-1, 4, 1)

    assert torch.equal(block.attn.windows[0], source_order)
    assert not torch.equal(block.attn.windows[0], timm_order_windows)


@pytest.mark.parametrize(
    ("mask", "mask_value"),
    [(None, -100.0), (torch.tensor([[[0.0, -100.0]]]), -100.0)],
)
def test_reference_attention_keeps_aligned_unshifted_windows_and_mask(
    monkeypatch: pytest.MonkeyPatch,
    mask: torch.Tensor | None,
    mask_value: float,
) -> None:
    _install_fake_timm(monkeypatch, create_model=lambda *_args, **_kwargs: None)
    block = FakeSwinBlock(shift_size=(0, 0), attention_mask=mask)
    value = torch.arange(4, dtype=torch.float32).view(1, 2, 2, 1)

    result = _reference_order_attention(block, value, mask_value=mask_value)

    assert torch.equal(result, value)
    assert block.attn.masks[0] is mask


def test_swin_backbone_load_error_names_optional_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_import = builtins.__import__

    def import_without_timm(
        name: str,
        globals: Mapping[str, object] | None = None,
        locals: Mapping[str, object] | None = None,
        fromlist: Sequence[str] | None = (),
        level: int = 0,
    ) -> ModuleType:
        if name == "timm":
            raise ImportError("missing timm")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", import_without_timm)

    with pytest.raises(ImportError, match="TimmSwinBackbone requires the timm package"):
        TimmSwinBackbone("swin_tiny_patch4_window7_224", mask_value=-100.0)


@pytest.mark.parametrize(
    ("use_sdpa", "expected_fused_attn"),
    [(None, True), (True, True), (False, False)],
)
def test_swin_backbone_initializes_timm_and_returns_normalized_stages(
    monkeypatch: pytest.MonkeyPatch,
    use_sdpa: bool | None,
    expected_fused_attn: bool,
) -> None:
    block = FakeSwinBlock(shift_size=(0, 0), attention_mask=None)

    class FakePatchEmbed(nn.Module):
        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            return torch.ones(pixel_values.shape[0], 2, 2, 8)

    class FakeSwin(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_features = 8
            self.patch_embed = FakePatchEmbed()
            self.block = block
            self.norm = nn.LayerNorm(8)

        def forward_intermediates(
            self,
            pixel_values: torch.Tensor,
            *,
            indices: list[int],
            norm: bool,
            intermediates_only: bool,
        ) -> list[torch.Tensor]:
            assert indices == [0, 1, 2, 3]
            assert not norm
            assert intermediates_only
            batch = pixel_values.shape[0]
            return [torch.ones(batch, channels, 2, 2) for channels in (1, 2, 4, 8)]

    model = FakeSwin()
    _install_fake_timm(monkeypatch, create_model=lambda *_args, **_kwargs: model)
    if use_sdpa is None:
        backbone = TimmSwinBackbone("swin_tiny_patch4_window7_224", mask_value=-100.0)
    else:
        backbone = TimmSwinBackbone(
            "swin_tiny_patch4_window7_224", mask_value=-100.0, use_sdpa=use_sdpa
        )

    assert block.attn.fused_attn is expected_fused_attn
    model = cast(FakeSwin, backbone.model)
    assert cast(nn.LayerNorm, model.norm0).normalized_shape == (1,)
    assert cast(nn.LayerNorm, model.norm1).normalized_shape == (2,)
    assert cast(nn.LayerNorm, model.norm2).normalized_shape == (4,)

    pixel_values = torch.ones(2, 3, 8, 8)
    patch_tokens, stages = backbone(pixel_values)
    assert patch_tokens.shape == (2, 4, 8)
    assert [stage.shape for stage in stages] == [
        (2, 1, 2, 2),
        (2, 2, 2, 2),
        (2, 4, 2, 2),
        (2, 8, 2, 2),
    ]
    assert all(stage.is_contiguous() for stage in stages)
    assert block.attn.initialized == 1

    backbone(pixel_values)
    assert block.attn.initialized == 1
