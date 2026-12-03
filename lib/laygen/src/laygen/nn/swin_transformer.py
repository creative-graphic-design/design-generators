"""Timm Swin features with reference-compatible shifted-window padding."""

from __future__ import annotations

import re
from collections.abc import Mapping
from types import MethodType
from typing import TYPE_CHECKING, Literal, Protocol, cast

import torch
import torch.nn.functional as F
from jaxtyping import Float, Shaped
from torch import nn

if TYPE_CHECKING:
    from timm.models.swin_transformer import SwinTransformer, SwinTransformerBlock

SwinArchitecture = Literal[
    "swin_base_patch4_window12_384",
    "swin_large_patch4_window12_384",
    "swin_tiny_patch4_window7_224",
    "swin_small_patch4_window7_224",
]


class _TimmModelFactory(Protocol):
    def __call__(
        self,
        model_name: str,
        *,
        pretrained: bool,
        num_classes: int,
        global_pool: str,
        img_size: int | tuple[int, int],
        strict_img_size: bool,
        embed_dim: int | None,
        depths: tuple[int, int, int, int] | None,
        num_heads: tuple[int, int, int, int] | None,
        window_size: int | tuple[int, int] | None,
    ) -> nn.Module: ...


def convert_swin_state_dict(
    state_dict: Mapping[str, Shaped[torch.Tensor, ...]], *, prefix: str = ""
) -> dict[str, Shaped[torch.Tensor, ...]]:
    """Map canonical Swin stage keys to timm's stage layout."""
    converted: dict[str, Shaped[torch.Tensor, ...]] = {}
    for key, value in state_dict.items():
        if prefix and not key.startswith(prefix):
            continue

        name = key.removeprefix(prefix)
        match = re.match(r"layers\.(\d+)\.downsample\.(.+)", name)
        if match:
            name = f"layers.{int(match.group(1)) + 1}.downsample.{match.group(2)}"

        norm_match = re.fullmatch(r"norm(\d+)\.(weight|bias)", name)
        if norm_match and norm_match.group(1) == "3":
            name = f"norm.{norm_match.group(2)}"

        converted[name] = value

    return converted


def _reference_order_attention(
    block: nn.Module,
    value: Float[torch.Tensor, "batch height width channels"],
    *,
    mask_value: float,
) -> Float[torch.Tensor, "batch height width channels"]:
    # Match reference pad/shift/crop order to align non-divisible boundary windows and masks.
    from timm.models.swin_transformer import window_partition, window_reverse

    swin_block: SwinTransformerBlock = cast("SwinTransformerBlock", block)
    _batch, height, width, channels = value.shape
    window_h, window_w = swin_block.window_size
    pad_h = (window_h - height % window_h) % window_h
    pad_w = (window_w - width % window_w) % window_w
    value = F.pad(value, (0, 0, 0, pad_w, 0, pad_h))
    if any(swin_block.shift_size):
        value = torch.roll(
            value, shifts=tuple(-v for v in swin_block.shift_size), dims=(1, 2)
        )

    padded_h, padded_w = value.shape[1:3]
    mask = swin_block.get_attn_mask(value)
    if mask is not None and mask_value != -100.0:
        mask = mask.masked_fill(mask != 0, mask_value)

    windows = window_partition(value, swin_block.window_size).reshape(
        -1, swin_block.window_area, channels
    )
    attended = swin_block.attn(windows, mask=mask).reshape(
        -1, window_h, window_w, channels
    )
    value = window_reverse(attended, swin_block.window_size, padded_h, padded_w)
    if any(swin_block.shift_size):
        value = torch.roll(value, shifts=swin_block.shift_size, dims=(1, 2))

    if pad_h or pad_w:
        value = value[:, :height, :width, :].contiguous()

    return value


class TimmSwinBackbone(nn.Module):
    """Return patch tokens and four normalized Swin stage maps."""

    def __init__(
        self,
        architecture: SwinArchitecture,
        *,
        mask_value: float,
        use_sdpa: bool = True,
        image_size: int | tuple[int, int] = 1024,
        embed_dim: int | None = None,
        depths: tuple[int, int, int, int] | None = None,
        num_heads: tuple[int, int, int, int] | None = None,
        window_size: int | tuple[int, int] | None = None,
    ) -> None:
        """Build a timm Swin model for a released checkpoint architecture."""
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise ImportError("TimmSwinBackbone requires the timm package") from exc

        self.mask_value = mask_value
        self._attention_buffers_initialized = False
        self.model: SwinTransformer = cast(
            "SwinTransformer",
            cast(_TimmModelFactory, timm.create_model)(
                architecture,
                pretrained=False,
                num_classes=0,
                global_pool="",
                img_size=image_size,
                strict_img_size=False,
                embed_dim=embed_dim,
                depths=depths,
                num_heads=num_heads,
                window_size=window_size,
            ),
        )
        stage_width = self.model.num_features // 8
        self.feature_channels = (
            stage_width,
            stage_width * 2,
            stage_width * 4,
            stage_width * 8,
        )
        # Match each reference's attention path; fused kernels can round differently.
        for block in self.model.modules():
            if hasattr(block, "attn"):
                vars(cast("SwinTransformerBlock", block).attn)["fused_attn"] = use_sdpa

        dimensions = self.model.num_features
        channels = (dimensions // 8, dimensions // 4, dimensions // 2)
        for index, channel in enumerate(channels):
            self.model.add_module(f"norm{index}", nn.LayerNorm(channel))

        for block in self.model.modules():
            if hasattr(block, "shift_size") and hasattr(block, "get_attn_mask"):
                block = cast("SwinTransformerBlock", block)
                vars(block)["_attn"] = MethodType(
                    lambda current, feature: _reference_order_attention(
                        current, feature, mask_value=self.mask_value
                    ),
                    block,
                )

    def forward(
        self, pixel_values: Float[torch.Tensor, "batch 3 height width"]
    ) -> tuple[
        Float[torch.Tensor, "batch tokens channels"],
        tuple[Float[torch.Tensor, "batch channels height width"], ...],
    ]:
        """Return patch embedding tokens and normalized stage feature maps."""
        model = self.model
        if not self._attention_buffers_initialized:
            # Transformers may skip initialization of timm's non-persistent indices.
            for block in model.modules():
                if hasattr(block, "attn"):
                    cast("SwinTransformerBlock", block).attn._init_buffers()

            self._attention_buffers_initialized = True

        patch = model.patch_embed(pixel_values)
        patch_tokens = patch.reshape(patch.shape[0], -1, patch.shape[-1])
        outputs = model.forward_intermediates(
            pixel_values,
            indices=[0, 1, 2, 3],
            norm=False,
            intermediates_only=True,
        )
        stages = tuple(
            getattr(model, f"norm{index}")(feature.permute(0, 2, 3, 1))
            .permute(0, 3, 1, 2)
            .contiguous()
            if index < 3
            else model.norm(feature.permute(0, 2, 3, 1))
            .permute(0, 3, 1, 2)
            .contiguous()
            for index, feature in enumerate(cast(list[torch.Tensor], outputs))
        )
        return patch_tokens, stages
