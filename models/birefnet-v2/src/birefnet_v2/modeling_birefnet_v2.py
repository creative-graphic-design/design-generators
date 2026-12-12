"""Transformers model for BiRefNet-V2 image segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import timm
import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float, Shaped
from timm.layers.pos_embed_sincos import RotaryEmbeddingDinoV3
from torch import nn
from transformers import PreTrainedModel
from transformers.utils import ModelOutput

from .configuration_birefnet_v2 import BiRefNetV2Config


@dataclass
class BiRefNetV2Output(ModelOutput):
    """Segmentation logits returned by BiRefNet-V2."""

    logits: Float[torch.Tensor, "batch 1 height width"]


def create_dinov3_backbone(
    model_name: str, out_indices: tuple[int, int, int, int]
) -> nn.Module:
    """Build a timm DINOv3 feature extractor for the configured checkpoint.

    Args:
        model_name: Registered timm DINOv3 model name.
        out_indices: Transformer block outputs used as the four feature maps.

    Returns:
        A DINOv3 feature extractor with dynamic input-size support.
    """
    backbone = timm.create_model(
        model_name=model_name,
        pretrained=False,
        features_only=True,
        dynamic_img_size=True,
        out_indices=out_indices,
    )
    for module in backbone.modules():
        if isinstance(module, RotaryEmbeddingDinoV3):
            # Persist timm's deterministic RoPE periods so meta-device loading
            # restores them.
            periods = module._buffers["periods"]
            if not isinstance(periods, torch.Tensor):
                raise TypeError("DINOv3 rotary periods must be a tensor")

            module.register_buffer("periods", periods, persistent=True)

    return backbone


class _Permute(nn.Module):
    def __init__(self, dims: tuple[int, ...]) -> None:
        super().__init__()
        self.dims = dims

    def forward(
        self, tensor: Float[torch.Tensor, "batch channels height width"]
    ) -> Float[torch.Tensor, "batch height width channels"]:
        return tensor.permute(self.dims)


def _build_norm(
    channels: int,
) -> nn.Sequential[Shaped[torch.Tensor, "... channel"]]:
    """Build the reference LayerNorm for channels-first features."""
    return nn.Sequential(
        _Permute((0, 2, 3, 1)),
        nn.LayerNorm(channels, eps=1e-6),
        _Permute((0, 3, 1, 2)),
    )


def _image_to_patches(
    image: Float[torch.Tensor, "batch 3 height width"],
    patch_height: int,
    patch_width: int,
    overlap: float,
) -> Float[torch.Tensor, "batch channels height width"]:
    """Pack local image neighborhoods into channels for one decoder scale."""
    overlap_height = int(overlap * patch_height) if overlap < 1 else int(overlap)
    overlap_width = int(overlap * patch_width) if overlap < 1 else int(overlap)
    if overlap_height == 0 and overlap_width == 0:
        return rearrange(
            image,
            "b c (h gh) (w gw) -> b (c gh gw) h w",
            gh=patch_height,
            gw=patch_width,
        )

    patch_height += 2 * overlap_height
    patch_width += 2 * overlap_width
    padded = F.pad(
        image,
        (overlap_width, overlap_width, overlap_height, overlap_height),
        mode="reflect",
    )
    patches = padded.unfold(2, patch_height, patch_height - 2 * overlap_height)
    patches = patches.unfold(3, patch_width, patch_width - 2 * overlap_width)
    patches = patches.permute(0, 1, 4, 5, 2, 3).contiguous()
    return patches.flatten(1, 3)


class PatchProjection(nn.Module):
    """Compress a high-dimensional image patch before detail projection."""

    def __init__(self, input_channels: int, output_channels: int) -> None:
        """Initialize the normalization and activation around the projection."""
        super().__init__()
        self.proj = nn.Conv2d(input_channels, output_channels, 1, bias=False)
        self.norm = _build_norm(output_channels)
        self.act = nn.GELU()

    def forward(
        self, value: Float[torch.Tensor, "batch channels height width"]
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Project detail channels to the shared intermediate width."""
        return self.act(self.norm(self.proj(value)))


class SimpleConvs(nn.Module):
    """Project a packed image patch into a decoder feature map."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        inter_channels: int,
        compress_dim: int = 64,
    ) -> None:
        """Initialize the optional input compression and two convolutions."""
        super().__init__()
        self.compress = (
            PatchProjection(input_channels, compress_dim)
            if compress_dim and input_channels > compress_dim
            else None
        )
        if self.compress is not None:
            input_channels = compress_dim

        self.blocks = nn.Sequential(
            nn.Conv2d(input_channels, inter_channels, 3, padding=1, bias=False),
            _build_norm(inter_channels),
            nn.GELU(),
            nn.Conv2d(inter_channels, output_channels, 3, padding=1, bias=False),
            _build_norm(output_channels),
            nn.GELU(),
        )

    def forward(
        self, value: Float[torch.Tensor, "batch channels height width"]
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Return the learned detail feature map."""
        if self.compress is not None:
            value = self.compress(value)

        return self.blocks(value)


class SemanticallyGuidedGateConv(nn.Module):
    """Gate image detail with semantic features using local convolutions."""

    def __init__(self, semantic_channels: int, detail_channels: int) -> None:
        """Initialize semantic/detail projections and a sigmoid gate."""
        super().__init__()
        middle_channels = max(16, detail_channels // 4)
        self.conv_sem_align = nn.Conv2d(
            semantic_channels, middle_channels, 1, bias=False
        )
        self.conv_det_align = nn.Conv2d(detail_channels, middle_channels, 1, bias=False)
        self.branch_1x1 = nn.Conv2d(middle_channels * 2, middle_channels, 1, bias=False)
        self.branch_3x3 = nn.Sequential(
            nn.Conv2d(
                middle_channels * 2,
                middle_channels * 2,
                3,
                padding=1,
                groups=middle_channels * 2,
                bias=False,
            ),
            nn.Conv2d(middle_channels * 2, middle_channels, 1, bias=False),
        )
        self.norm = _build_norm(middle_channels)
        self.act = nn.GELU()
        self.conv_out = nn.Conv2d(middle_channels, detail_channels, 1)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Initialize the gate near an open state, matching the reference."""
        nn.init.constant_(cast(torch.Tensor, self.conv_out.bias), 2.0)
        nn.init.normal_(self.conv_out.weight, std=0.001)
        nn.init.kaiming_normal_(self.conv_sem_align.weight, mode="fan_out")
        nn.init.kaiming_normal_(self.conv_det_align.weight, mode="fan_out")
        nn.init.kaiming_normal_(self.branch_1x1.weight, mode="fan_out")
        first_branch = cast(nn.Conv2d, self.branch_3x3[0])
        second_branch = cast(nn.Conv2d, self.branch_3x3[1])
        nn.init.kaiming_normal_(first_branch.weight, mode="fan_out")
        nn.init.kaiming_normal_(second_branch.weight, mode="fan_out")

    def forward(
        self,
        semantic: Float[torch.Tensor, "batch channels height width"],
        detail: Float[torch.Tensor, "batch channels height width"],
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Use semantics to filter the high-frequency image feature."""
        if semantic.shape[-2:] != detail.shape[-2:]:
            semantic = F.interpolate(
                semantic, size=detail.shape[-2:], mode="bilinear", align_corners=True
            )

        fused = torch.cat(
            (self.conv_sem_align(semantic), self.conv_det_align(detail)), dim=1
        )
        gate_features = self.act(
            self.norm(self.branch_1x1(fused) + self.branch_3x3(fused))
        )
        return detail * torch.sigmoid(self.conv_out(gate_features))


class SemanticallyGuidedGateWindowAttn(nn.Module):
    """Gate image detail by attending to semantic features within windows."""

    def __init__(
        self, semantic_channels: int, detail_channels: int, window_size: int
    ) -> None:
        """Initialize query, key/value, and detail-gate projections."""
        super().__init__()
        self.window_size = window_size
        self.attn_dim = max(32, detail_channels)
        self.num_heads = max(1, self.attn_dim // 16)
        self.head_dim = self.attn_dim // self.num_heads
        self.q_proj = nn.Sequential(
            nn.Conv2d(detail_channels, self.attn_dim, 1, bias=False),
            _build_norm(self.attn_dim),
        )
        self.kv_proj = nn.Sequential(
            nn.Conv2d(semantic_channels, self.attn_dim * 2, 1, bias=False),
            _build_norm(self.attn_dim * 2),
        )
        self.out_proj = nn.Conv2d(self.attn_dim, detail_channels, 1, bias=False)
        self.gate_proj = nn.Conv2d(detail_channels, detail_channels, 1)
        nn.init.constant_(cast(torch.Tensor, self.gate_proj.bias), 2.0)
        nn.init.normal_(self.gate_proj.weight, std=0.001)
        nn.init.zeros_(self.out_proj.weight)

    def _attend(
        self,
        query_map: Float[torch.Tensor, "batch channels height width"],
        key_value_map: Float[torch.Tensor, "batch channels height width"],
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Apply scaled dot-product attention to flattened spatial maps."""
        batch, _, height, width = query_map.shape
        positions = height * width
        query = (
            query_map.flatten(2)
            .reshape(batch, self.num_heads, self.head_dim, positions)
            .transpose(2, 3)
        )
        key_value = (
            key_value_map.flatten(2)
            .reshape(batch, 2, self.num_heads, self.head_dim, positions)
            .permute(1, 0, 2, 4, 3)
        )
        key, value = key_value.unbind(0)
        if torch.is_autocast_enabled("cuda"):
            dtype = torch.get_autocast_dtype("cuda")
            query, key, value = query.to(dtype), key.to(dtype), value.to(dtype)

        attended = F.scaled_dot_product_attention(query, key, value)
        return attended.transpose(2, 3).reshape(batch, self.attn_dim, height, width)

    def _window_attention(
        self,
        query_map: Float[torch.Tensor, "batch channels height width"],
        key_value_map: Float[torch.Tensor, "batch channels height width"],
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Run attention independently over padded fixed-size windows."""
        batch, _, height, width = query_map.shape
        window = self.window_size
        pad_height = (window - height % window) % window
        pad_width = (window - width % window) % window
        if pad_height or pad_width:
            query_map = F.pad(query_map, (0, pad_width, 0, pad_height))
            key_value_map = F.pad(key_value_map, (0, pad_width, 0, pad_height))

        padded_height, padded_width = height + pad_height, width + pad_width
        grid_height, grid_width = padded_height // window, padded_width // window
        window_batch = batch * grid_height * grid_width
        positions = window * window
        query = (
            query_map.reshape(
                batch, self.attn_dim, grid_height, window, grid_width, window
            )
            .permute(0, 2, 4, 1, 3, 5)
            .contiguous()
            .view(window_batch, self.attn_dim, positions)
        )
        key_value = (
            key_value_map.reshape(
                batch, 2 * self.attn_dim, grid_height, window, grid_width, window
            )
            .permute(0, 2, 4, 1, 3, 5)
            .contiguous()
            .view(window_batch, 2 * self.attn_dim, positions)
        )
        query = query.reshape(
            window_batch, self.num_heads, self.head_dim, positions
        ).transpose(2, 3)
        key_value = key_value.reshape(
            window_batch, 2, self.num_heads, self.head_dim, positions
        ).permute(1, 0, 2, 4, 3)
        key, value = key_value.unbind(0)
        if torch.is_autocast_enabled("cuda"):
            dtype = torch.get_autocast_dtype("cuda")
            query, key, value = query.to(dtype), key.to(dtype), value.to(dtype)

        attended = F.scaled_dot_product_attention(query, key, value)
        attended = attended.transpose(2, 3).reshape(
            window_batch, self.attn_dim, window, window
        )
        attended = (
            attended.view(batch, grid_height, grid_width, self.attn_dim, window, window)
            .permute(0, 3, 1, 4, 2, 5)
            .contiguous()
            .view(batch, self.attn_dim, padded_height, padded_width)
        )
        return attended[:, :, :height, :width]

    def forward(
        self,
        semantic: Float[torch.Tensor, "batch channels height width"],
        detail: Float[torch.Tensor, "batch channels height width"],
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Filter high-frequency features with local semantic attention."""
        if semantic.shape[-2:] != detail.shape[-2:]:
            semantic = F.interpolate(
                semantic, size=detail.shape[-2:], mode="bilinear", align_corners=True
            )

        query_map = self.q_proj(detail)
        key_value_map = self.kv_proj(semantic)
        if (
            detail.shape[-2] <= self.window_size
            and detail.shape[-1] <= self.window_size
        ):
            attended = self._attend(query_map, key_value_map)
        else:
            attended = self._window_attention(query_map, key_value_map)

        return detail * torch.sigmoid(self.gate_proj(self.out_proj(attended)))


class InwardReference(nn.Module):
    """Project and semantically gate one scale of original image detail."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        semantic_channels: int,
        inter_channels: int,
        compress_dim: int,
        overlap: float,
        window_size: int,
        use_window_gate: bool,
    ) -> None:
        """Initialize patch projection and the stage-specific semantic gate."""
        super().__init__()
        self.ipt_blk = SimpleConvs(
            input_channels, output_channels, inter_channels, compress_dim
        )
        if use_window_gate:
            self.gate = SemanticallyGuidedGateWindowAttn(
                semantic_channels, output_channels, window_size
            )
        else:
            self.gate = SemanticallyGuidedGateConv(semantic_channels, output_channels)

        self.use_gate = True
        self.patch_height = 1
        self.patch_width = 1
        self.overlap = overlap

    def forward(
        self,
        patches: Float[torch.Tensor, "batch channels height width"],
        target_size: tuple[int, int],
        semantic: Float[torch.Tensor, "batch channels height width"],
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Project image patches and use semantic features to filter them."""
        if patches.shape[-2:] != target_size:
            patches = F.interpolate(
                patches, size=target_size, mode="bilinear", align_corners=True
            )

        detail = self.ipt_blk(patches)
        return self.gate(semantic, detail)


class BasicLateralBlock(nn.Module):
    """Project one DINOv3 feature map into its decoder pyramid width."""

    def __init__(self, input_channels: int, output_channels: int) -> None:
        """Initialize a learned channel projection."""
        super().__init__()
        self.conv = nn.Conv2d(input_channels, output_channels, 1)

    def forward(
        self, value: Float[torch.Tensor, "batch channels height width"]
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Return the decoder-width feature map."""
        return self.conv(value)


class FFN(nn.Module):
    """Apply a two-layer feed-forward network to spatial tokens."""

    def __init__(self, channels: int, hidden_channels: int) -> None:
        """Initialize the token projections and GELU activation."""
        super().__init__()
        self.fc1 = nn.Linear(channels, hidden_channels)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_channels, channels)

    def forward(
        self, tokens: Float[torch.Tensor, "batch tokens channels"]
    ) -> Float[torch.Tensor, "batch tokens channels"]:
        """Return transformed tokens with the input's feature width."""
        return self.fc2(self.act(self.fc1(tokens)))


class LargeKernelAttention(nn.Module):
    """Apply multiplicative large-kernel spatial attention."""

    def __init__(self, channels: int) -> None:
        """Initialize depthwise and pointwise convolutions."""
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)
        self.dw_dilated = nn.Conv2d(
            channels, channels, 7, padding=9, dilation=3, groups=channels
        )
        self.pw = nn.Conv2d(channels, channels, 1)

    def forward(
        self, value: Float[torch.Tensor, "batch channels height width"]
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Return the input modulated by large-kernel features."""
        return value * self.pw(self.dw_dilated(self.dw(value)))


class LKABlock(nn.Module):
    """Combine large-kernel spatial attention with a token feed-forward path."""

    def __init__(self, channels: int) -> None:
        """Initialize normalization, projections, and the feed-forward path."""
        super().__init__()
        self.norm1 = _build_norm(channels)
        self.proj_in = nn.Conv2d(channels, channels, 1)
        self.act = nn.GELU()
        self.lka = LargeKernelAttention(channels)
        self.proj_out = nn.Conv2d(channels, channels, 1)
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = FFN(channels, channels * 2)

    def forward(
        self, value: Float[torch.Tensor, "batch channels height width"]
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Apply residual large-kernel and token mixing."""
        value = value + self.proj_out(
            self.lka(self.act(self.proj_in(self.norm1(value))))
        )
        tokens = value.flatten(2).transpose(1, 2)
        tokens = self.ffn(self.norm2(tokens))
        return value + tokens.transpose(1, 2).reshape_as(value)


class DualBranchDISBlock(nn.Module):
    """Fuse local boundary features with large-kernel context features."""

    def __init__(self, channels: int) -> None:
        """Initialize the boundary/context branches and gated fusion."""
        super().__init__()
        self.boundary_branch = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            _build_norm(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            _build_norm(channels),
        )
        self.context_branch = LKABlock(channels)
        self.fusion_gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1), nn.Sigmoid()
        )
        self.fusion_proj = nn.Conv2d(channels * 2, channels, 1)

    def forward(
        self, value: Float[torch.Tensor, "batch channels height width"]
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Blend fine boundaries and broad spatial context."""
        boundary = self.boundary_branch(value)
        context = self.context_branch(value)
        fused = torch.cat((boundary, context), dim=1)
        gate = self.fusion_gate(fused)
        return gate * boundary + (1.0 - gate) * context + 0.1 * self.fusion_proj(fused)


class BasicDecBlkDualBranch(nn.Module):
    """Project decoder features through the dual-branch residual block."""

    def __init__(
        self, input_channels: int, output_channels: int, inter_channels: int
    ) -> None:
        """Initialize the feature bottleneck and residual path."""
        super().__init__()
        self.conv_in = nn.Conv2d(input_channels, inter_channels, 1)
        self.norm_in = _build_norm(inter_channels)
        self.act_in = nn.GELU()
        self.dual_branch = DualBranchDISBlock(inter_channels)
        self.conv_out = nn.Conv2d(inter_channels, output_channels, 3, padding=1)
        self.norm_out = _build_norm(output_channels)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(input_channels, output_channels, 1, bias=False),
                _build_norm(output_channels),
            )
            if input_channels != output_channels
            else nn.Identity()
        )

    def forward(
        self, value: Float[torch.Tensor, "batch channels height width"]
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Return a residual feature map after dual-branch refinement."""
        identity = self.shortcut(value)
        features = self.act_in(self.norm_in(self.conv_in(value)))
        features = self.dual_branch(features)
        return self.norm_out(self.conv_out(features)) + identity


class BasicDecBlk(nn.Module):
    """Apply the deepest DINOv3 feature squeeze and ASPP context block."""

    def __init__(self, channels: int, inter_channels: int) -> None:
        """Initialize convolutional squeeze and multi-scale context branches."""
        super().__init__()
        self.conv_in = nn.Conv2d(channels, inter_channels, 3, padding=1)
        self.act_in = nn.GELU()
        self.aspp = ASPP(inter_channels)
        self.conv_out = nn.Conv2d(inter_channels, channels, 3, padding=1)
        self.norm_in = _build_norm(inter_channels)
        self.norm_out = _build_norm(channels)
        self.shortcut = nn.Identity()

    def forward(
        self, value: Float[torch.Tensor, "batch channels height width"]
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Return squeezed features with multi-scale context."""
        features = self.act_in(self.norm_in(self.conv_in(value)))
        return self.norm_out(self.conv_out(self.aspp(features))) + self.shortcut(value)


class ASPPModule(nn.Module):
    """Apply one atrous spatial pyramid convolution."""

    def __init__(self, input_channels: int, output_channels: int, rate: int) -> None:
        """Initialize an atrous convolution, normalization, and activation."""
        super().__init__()
        self.atrous_conv = nn.Conv2d(
            input_channels,
            output_channels,
            3 if rate != 1 else 1,
            padding=rate if rate != 1 else 0,
            dilation=rate,
            bias=False,
        )
        self.norm = _build_norm(output_channels)
        self.act = nn.GELU()

    def forward(
        self, value: Float[torch.Tensor, "batch channels height width"]
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Return the normalized atrous feature map."""
        return self.act(self.norm(self.atrous_conv(value)))


class ASPP(nn.Module):
    """Combine four atrous features with a global pooled feature."""

    def __init__(self, channels: int, output_channels: int | None = None) -> None:
        """Initialize ASPP branches and their output projection."""
        super().__init__()
        output_channels = channels if output_channels is None else output_channels
        self.aspp1 = ASPPModule(channels, 256, 1)
        self.aspp2 = ASPPModule(channels, 256, 6)
        self.aspp3 = ASPPModule(channels, 256, 12)
        self.aspp4 = ASPPModule(channels, 256, 18)
        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(channels, 256, 1, bias=False),
            _build_norm(256),
            nn.GELU(),
        )
        self.conv1 = nn.Conv2d(1280, output_channels, 1, bias=False)
        self.norm1 = _build_norm(output_channels)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(0.5)

    def forward(
        self, value: Float[torch.Tensor, "batch channels height width"]
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Return the projected multi-scale context features."""
        branches = (
            self.aspp1(value),
            self.aspp2(value),
            self.aspp3(value),
            self.aspp4(value),
        )
        pooled = F.interpolate(
            self.global_avg_pool(value),
            size=value.shape[-2:],
            mode="bilinear",
            align_corners=True,
        )
        features = torch.cat((*branches, pooled), dim=1)
        return self.dropout(self.act(self.norm1(self.conv1(features))))


class GradientStage(nn.Module):
    """Inject learned boundary attention into one decoder feature stage."""

    def __init__(self, input_channels: int, hidden_channels: int = 16) -> None:
        """Initialize the stage feature path, prediction head, and attention head."""
        super().__init__()
        self.feature_block = "sepconv"
        self.feat = nn.Sequential(
            nn.Conv2d(
                input_channels,
                input_channels,
                3,
                padding=1,
                groups=input_channels,
                bias=False,
            ),
            _build_norm(input_channels),
            nn.GELU(),
            nn.Conv2d(input_channels, hidden_channels, 1, bias=False),
            _build_norm(hidden_channels),
            nn.GELU(),
        )
        self.gdt_convs_pred = nn.Sequential(nn.Conv2d(hidden_channels, 1, 1))
        self.inject = True
        self.gdt_convs_attn = nn.Sequential(
            nn.Conv2d(hidden_channels, input_channels, 1)
        )

    def forward(
        self, features: Float[torch.Tensor, "batch channels height width"]
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Apply a learned multiplicative boundary attention map."""
        edge_features = self.feat(features)
        attention = self.gdt_convs_attn(edge_features)
        return features * (1.0 + attention.sigmoid())


class GradientOR(nn.Module):
    """Run boundary feature injection at the three coarsest decoder stages."""

    def __init__(self, stage_channels: tuple[int, int, int]) -> None:
        """Initialize one learned boundary branch per decoder scale."""
        super().__init__()
        self.stages = nn.ModuleList(
            GradientStage(channels) for channels in stage_channels
        )

    def forward_stage(
        self, stage: int, features: Float[torch.Tensor, "batch channels height width"]
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Return features refined by their learned boundary attention."""
        return self.stages[stage](features)


class InwardReferences(nn.ModuleDict):
    """Build the five-stage locality-preserving image detail reference."""

    def __init__(self, config: BiRefNetV2Config) -> None:
        """Initialize image projections and stage-specific semantic gates."""
        super().__init__()
        neck_channels = config.decoder_channels
        decoder_outputs = (*neck_channels[1:], neck_channels[-1] // 2)
        patch_sizes = (32, 16, 8, 4, 1)
        overlap = config.patch_overlap
        patch_channels = tuple(
            3 * (size + 2 * int(overlap * size)) * (size + 2 * int(overlap * size))
            for size in patch_sizes
        )
        semantic_channels = (*neck_channels, decoder_outputs[-1])
        references: dict[str, InwardReference] = {}
        for index, (size, input_channels) in enumerate(
            zip(patch_sizes, patch_channels, strict=True)
        ):
            is_window_gate = index < 4
            reference = InwardReference(
                input_channels,
                config.inward_reference_channels,
                semantic_channels[index],
                64,
                64,
                overlap,
                config.sgg_window_size,
                is_window_gate,
            )
            reference.patch_height = size
            reference.patch_width = size
            references[str(index)] = reference

        super().__init__(references)

    def forward(
        self,
        image: Float[torch.Tensor, "batch 3 height width"],
        stage: int,
        semantic: Float[torch.Tensor, "batch channels height width"],
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Return semantic-gated local image details at one decoder scale."""
        reference = cast(InwardReference, self[str(stage)])
        patches = _image_to_patches(
            image, reference.patch_height, reference.patch_width, reference.overlap
        )
        return reference(patches, tuple(semantic.shape[-2:]), semantic)


class BiRefNetV2Decoder(nn.Module):
    """Decode four DINOv3 scales together with five image-detail references."""

    def __init__(self, config: BiRefNetV2Config) -> None:
        """Initialize the pyramid neck, decoder blocks, and reference streams."""
        super().__init__()
        self.config = config
        decoder_channels = config.decoder_channels
        self.pyramid_necks = nn.ModuleList(
            BasicLateralBlock(config.backbone_channels, channels)
            for channels in decoder_channels
        )
        decoder_outputs = (*decoder_channels[1:], decoder_channels[-1] // 2)
        self.inward_refs = InwardReferences(config)
        decoder_inputs = tuple(
            channels + config.inward_reference_channels for channels in decoder_channels
        )
        self.decoder_blocks = nn.ModuleList(
            BasicDecBlkDualBranch(
                input_channels, output_channels, config.decoder_inter_channels
            )
            for input_channels, output_channels in zip(
                decoder_inputs, decoder_outputs, strict=True
            )
        )
        output_channels = decoder_outputs[-1] + config.inward_reference_channels
        self.conv_out1 = nn.Sequential(nn.Conv2d(output_channels, 1, 1))
        self.conv_ms_spvns = nn.ModuleList(
            nn.Conv2d(decoder_outputs[index], 1, 1) for index in range(3)
        )
        self.or_module = GradientOR(decoder_outputs[:3])

    def forward(
        self,
        image: Float[torch.Tensor, "batch 3 height width"],
        backbone_features: tuple[
            Float[torch.Tensor, "batch channels height width"],
            Float[torch.Tensor, "batch channels height width"],
            Float[torch.Tensor, "batch channels height width"],
            Float[torch.Tensor, "batch channels height width"],
        ],
    ) -> Float[torch.Tensor, "batch 1 height width"]:
        """Fuse semantic pyramid features with local image details."""
        height, width = image.shape[-2:]
        size_templates = tuple(
            (height // divisor, width // divisor) for divisor in (32, 16, 8, 4)
        )
        feature_list = list(reversed(backbone_features))
        for index in range(4):
            feature_list[index] = self.pyramid_necks[index](
                F.interpolate(
                    feature_list[index],
                    size=size_templates[index],
                    mode="bilinear",
                    align_corners=True,
                )
            )

        previous_output: Float[torch.Tensor, "batch channels height width"] | None = (
            None
        )
        output: Float[torch.Tensor, "batch channels height width"] | None = None
        for stage in range(4):
            feature = feature_list[stage]
            if previous_output is not None:
                feature = feature + F.interpolate(
                    previous_output,
                    size=feature.shape[-2:],
                    mode="bilinear",
                    align_corners=True,
                )

            detail = self.inward_refs(image, stage, feature)
            feature = self.decoder_blocks[stage](torch.cat((feature, detail), dim=1))
            if stage < 3:
                feature = self.or_module.forward_stage(stage, feature)

            previous_output = feature
            output = feature

        if output is None:
            raise RuntimeError(
                "BiRefNet-V2 decoder did not produce a final feature map"
            )

        output = F.interpolate(
            output, size=image.shape[-2:], mode="bilinear", align_corners=True
        )
        detail = self.inward_refs(image, 4, output)
        return self.conv_out1(torch.cat((output, detail), dim=1))


class BiRefNetV2PreTrainedModel(PreTrainedModel):
    """Base class with BiRefNet-V2 configuration and initialization behavior."""

    config_class = BiRefNetV2Config
    main_input_name = "pixel_values"


class BiRefNetV2Model(BiRefNetV2PreTrainedModel):
    """Predict full-resolution foreground segmentation logits."""

    def __init__(self, config: BiRefNetV2Config) -> None:
        """Initialize the configured DINOv3 feature encoder and V2 decoder."""
        super().__init__(config)
        self.bb = create_dinov3_backbone(
            config.backbone_name, config.backbone_out_indices
        )
        self.squeeze_module = nn.Sequential(
            BasicDecBlk(config.backbone_channels, config.decoder_inter_channels)
        )
        self.decoder = BiRefNetV2Decoder(config)
        self.post_init()

    def forward(
        self,
        pixel_values: Float[torch.Tensor, "batch 3 height width"],
        return_dict: bool | None = None,
    ) -> BiRefNetV2Output | tuple[Float[torch.Tensor, "batch 1 height width"], ...]:
        """Return mask logits for normalized RGB input tensors.

        Args:
            pixel_values: RGB images normalized by `BiRefNetV2ImageProcessor`.
            return_dict: Whether to return `BiRefNetV2Output` or a tuple.

        Returns:
            Full-resolution single-channel segmentation logits.
        """
        height, width = pixel_values.shape[-2:]
        divisor = 32
        if height % divisor or width % divisor:
            raise ValueError(
                f"Input height and width must be multiples of 32; got {(height, width)}"
            )

        if (height, width) != self.config.image_size:
            pixel_values = F.interpolate(
                pixel_values,
                size=self.config.image_size,
                mode="bilinear",
                align_corners=True,
            )

        features = cast(
            tuple[Float[torch.Tensor, "batch channels height width"], ...],
            self.bb(pixel_values),
        )
        if len(features) != 4:
            raise ValueError(
                f"Expected four DINOv3 feature maps, received {len(features)}"
            )

        squeezed = self.squeeze_module(features[-1])
        backbone_features = (features[0], features[1], features[2], squeezed)
        logits = self.decoder(pixel_values, backbone_features)
        output = BiRefNetV2Output(logits=logits)
        should_return_dict = (
            self.config.use_return_dict if return_dict is None else return_dict
        )
        return output if should_return_dict else output.to_tuple()
