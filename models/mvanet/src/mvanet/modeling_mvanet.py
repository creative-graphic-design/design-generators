"""MVANet network components used by the released inference checkpoint."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, Literal

import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float
from laygen.nn.swin_transformer import TimmSwinBackbone
from torch import nn
from transformers import PreTrainedModel
from transformers.utils import ModelOutput

from .configuration_mvanet import MVANetConfig

Interpolation = Literal["nearest", "bilinear"]


def _make_cbr(in_channels: int, out_channels: int) -> nn.Sequential:
    """Build a convolution, batch-normalization, and PReLU block."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.PReLU(),
    )


def _make_cbg(in_channels: int, out_channels: int) -> nn.Sequential:
    """Build a convolution, batch-normalization, and GELU block."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.GELU(),
    )


def _rescale_to(
    values: Float[torch.Tensor, "batch channels height width"],
    scale_factor: float = 2,
    interpolation: Interpolation = "nearest",
) -> Float[torch.Tensor, "batch channels height width"]:
    """Resize a tensor by a scale factor."""
    return F.interpolate(values, scale_factor=scale_factor, mode=interpolation)


def _resize_as(
    values: Float[torch.Tensor, "batch channels height width"],
    target: Float[torch.Tensor, "batch channels target_height target_width"],
    interpolation: Interpolation = "bilinear",
) -> Float[torch.Tensor, "batch channels target_height target_width"]:
    """Resize a tensor to another tensor's spatial dimensions."""
    return F.interpolate(values, size=target.shape[-2:], mode=interpolation)


def _image_to_patches(
    images: Float[torch.Tensor, "batch channels height width"],
) -> Float[torch.Tensor, "views channels patch_height patch_width"]:
    """Split each image into four ordered quadrants."""
    return rearrange(images, "b c (hg h) (wg w) -> (hg wg b) c h w", hg=2, wg=2)


def _patches_to_image(
    patches: Float[torch.Tensor, "views channels height width"],
) -> Float[torch.Tensor, "batch channels image_height image_width"]:
    """Join four ordered quadrants into an image batch."""
    return rearrange(patches, "(hg wg b) c h w -> b c (hg h) (wg w)", hg=2, wg=2)


class _PositionEmbeddingSine:
    def __init__(
        self,
        num_pos_feats: int = 64,
        temperature: int = 10000,
        normalize: bool = False,
        scale: float | None = None,
    ) -> None:
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and not normalize:
            raise ValueError("normalize must be true when scale is set")

        self.scale = 2 * math.pi if scale is None else scale

    def __call__(
        self, batch: int, height: int, width: int, device: torch.device
    ) -> Float[torch.Tensor, "batch channels height width"]:
        mask = torch.zeros((batch, height, width), dtype=torch.bool, device=device)
        valid = ~mask
        y_positions = valid.cumsum(dim=1, dtype=torch.float32)
        x_positions = valid.cumsum(dim=2, dtype=torch.float32)
        if self.normalize:
            epsilon = 1e-6
            y_positions = (
                (y_positions - 0.5) / (y_positions[:, -1:, :] + epsilon) * self.scale
            )
            x_positions = (
                (x_positions - 0.5) / (x_positions[:, :, -1:] + epsilon) * self.scale
            )

        dimensions = self.temperature ** (
            2
            * (
                torch.arange(0, self.num_pos_feats, dtype=torch.float32, device=device)
                // 2
            )
            / self.num_pos_feats
        )
        x_embedding = x_positions[:, :, :, None] / dimensions
        y_embedding = y_positions[:, :, :, None] / dimensions
        x_embedding = torch.stack(
            (x_embedding[:, :, :, 0::2].sin(), x_embedding[:, :, :, 1::2].cos()), dim=4
        ).flatten(3)
        y_embedding = torch.stack(
            (y_embedding[:, :, :, 0::2].sin(), y_embedding[:, :, :, 1::2].cos()), dim=4
        ).flatten(3)
        return torch.cat((y_embedding, x_embedding), dim=3).permute(0, 3, 1, 2)


class _MVANetMCLM(nn.Module):
    def __init__(
        self, d_model: int, num_heads: int, pool_ratios: Sequence[int]
    ) -> None:
        super().__init__()
        self.attention = nn.ModuleList(
            [nn.MultiheadAttention(d_model, num_heads, dropout=0.1) for _ in range(5)]
        )
        self.linear3 = nn.Linear(d_model, d_model * 2)
        self.linear4 = nn.Linear(d_model * 2, d_model)
        self.linear5 = nn.Linear(d_model, d_model * 2)
        self.linear6 = nn.Linear(d_model * 2, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)
        self.dropout1 = nn.Dropout(0.1)
        self.dropout2 = nn.Dropout(0.1)
        self.activation = F.relu
        self.pool_ratios = tuple(pool_ratios)
        self.positional_encoding = _PositionEmbeddingSine(
            num_pos_feats=d_model // 2, normalize=True
        )

    def forward(
        self,
        local: Float[torch.Tensor, "views channels height width"],
        global_view: Float[torch.Tensor, "batch channels global_height global_width"],
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Fuse global and pooled local image features."""
        _, _, height, width = local.size()
        local_image = rearrange(
            local, "(hg wg b) c h w -> b c (hg h) (wg w)", hg=2, wg=2
        )
        pooled_features = []
        pooled_positions = []
        for ratio in self.pool_ratios:
            pooled_height = round(height / ratio)
            pooled_width = round(width / ratio)
            pooled = F.adaptive_avg_pool2d(local_image, (pooled_height, pooled_width))
            pooled_features.append(rearrange(pooled, "b c h w -> (h w) b c"))
            position = self.positional_encoding(
                pooled.shape[0], pooled.shape[2], pooled.shape[3], pooled.device
            )
            pooled_positions.append(rearrange(position, "b c h w -> (h w) b c"))

        pooled = torch.cat(pooled_features, dim=0)
        pooled_position = torch.cat(pooled_positions, dim=0)
        global_position = self.positional_encoding(
            global_view.shape[0],
            global_view.shape[2],
            global_view.shape[3],
            global_view.device,
        )
        global_position = rearrange(global_position, "b c h w -> (h w) b c")
        global_tokens = rearrange(global_view, "b c h w -> (h w) b c")
        global_tokens = global_tokens + self.dropout1(
            self.attention[0](
                global_tokens + global_position, pooled + pooled_position, pooled
            )[0]
        )
        global_tokens = self.norm1(global_tokens)
        global_tokens = global_tokens + self.dropout2(
            self.linear6(
                self.dropout(self.activation(self.linear5(global_tokens)).clone())
            )
        )
        global_tokens = self.norm2(global_tokens)

        local_tokens = rearrange(local, "b c h w -> (h w) b c")
        global_windows = rearrange(
            global_tokens, "(h w) b c -> h w b c", h=height, w=width
        )
        global_windows = rearrange(
            global_windows, "(ng h) (nw w) b c -> (h w) (ng nw b) c", ng=2, nw=2
        )
        outputs = [
            self.attention[index + 1](query, key, key)[0]
            for index, (query, key) in enumerate(
                zip(
                    local_tokens.chunk(4, dim=1),
                    global_windows.chunk(4, dim=1),
                    strict=True,
                )
            )
        ]
        local_tokens = local_tokens + self.dropout1(torch.cat(outputs, dim=1))
        local_tokens = self.norm1(local_tokens)
        local_tokens = local_tokens + self.dropout2(
            self.linear4(
                self.dropout(self.activation(self.linear3(local_tokens)).clone())
            )
        )
        local_tokens = self.norm2(local_tokens)
        return rearrange(
            torch.cat((local_tokens, global_tokens), dim=1),
            "(h w) b c -> b c h w",
            h=height,
            w=width,
        )


class _MVANetMCRM(nn.Module):
    def __init__(
        self, d_model: int, num_heads: int, pool_ratios: Sequence[int]
    ) -> None:
        super().__init__()
        self.attention = nn.ModuleList(
            [nn.MultiheadAttention(d_model, num_heads, dropout=0.1) for _ in range(4)]
        )
        self.linear3 = nn.Linear(d_model, d_model * 2)
        self.linear4 = nn.Linear(d_model * 2, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)
        self.dropout1 = nn.Dropout(0.1)
        self.dropout2 = nn.Dropout(0.1)
        self.sigmoid = nn.Sigmoid()
        self.activation = F.relu
        self.sal_conv = nn.Conv2d(d_model, 1, 1)
        self.pool_ratios = tuple(pool_ratios)

    def forward(
        self, features: Float[torch.Tensor, "views channels height width"]
    ) -> Float[torch.Tensor, "views channels height width"]:
        """Refine local features using global attention."""
        _, channels, height, width = features.size()
        local, global_view = features.split([4, 1], dim=0)
        global_patches = rearrange(
            global_view, "b c (hg h) (wg w) -> (hg wg b) c h w", hg=2, wg=2
        )
        attention_map = self.sigmoid(self.sal_conv(global_view))
        attention_map = F.interpolate(
            attention_map, size=_patches_to_image(local).shape[-2:], mode="nearest"
        )
        local = local * rearrange(
            attention_map, "b c (hg h) (wg w) -> (hg wg b) c h w", hg=2, wg=2
        )
        pooled = []
        for ratio in self.pool_ratios:
            pooled_size = (round(height / ratio), round(width / ratio))
            pooled_view = F.adaptive_avg_pool2d(global_patches, pooled_size)
            pooled.append(rearrange(pooled_view, "nl c h w -> nl c (h w)"))

        pooled_keys = rearrange(torch.cat(pooled, dim=2), "nl c nphw -> nl nphw 1 c")
        local_queries = rearrange(local, "nl c h w -> nl (h w) 1 c")
        attended = []
        for index, query in enumerate(local_queries.unbind(dim=0)):
            key = pooled_keys[index]
            attended.append(self.attention[index](query, key, key)[0])

        local_tokens = local.view(4, channels, -1).permute(2, 0, 1)
        local_tokens = local_tokens + self.dropout1(torch.cat(attended, dim=1))
        local_tokens = self.norm1(local_tokens)
        local_tokens = local_tokens + self.dropout2(
            self.linear4(
                self.dropout(self.activation(self.linear3(local_tokens)).clone())
            )
        )
        local_tokens = self.norm2(local_tokens)
        local = local_tokens.permute(1, 2, 0).reshape(4, channels, height, width)
        global_view = global_view + F.interpolate(
            _patches_to_image(local), size=global_view.shape[-2:], mode="nearest"
        )
        return torch.cat((local, global_view), dim=0)


class MVANetCore(nn.Module):
    """MVANet encoder, multi-view feature blocks, and mask head."""

    def __init__(self, config: MVANetConfig) -> None:
        """Construct inference layers from the model's dimensions and Swin options."""
        super().__init__()
        self.backbone = TimmSwinBackbone(
            config.swin_architecture,
            mask_value=-100.0,
            use_sdpa=False,
            image_size=config.input_size,
            embed_dim=config.swin_embed_dim,
            depths=config.swin_depths,
            num_heads=config.swin_num_heads,
            window_size=config.swin_window_size,
        )

        embedding_dim = config.embedding_dim
        channels = self.backbone.feature_channels
        self.output5 = _make_cbr(channels[3], embedding_dim)
        self.output4 = _make_cbr(channels[2], embedding_dim)
        self.output3 = _make_cbr(channels[1], embedding_dim)
        self.output2 = _make_cbr(channels[0], embedding_dim)
        self.output1 = _make_cbr(channels[0], embedding_dim)
        self.multifieldcrossatt = _MVANetMCLM(embedding_dim, 1, config.mclm_pool_ratios)

        self.conv1 = _make_cbr(embedding_dim, embedding_dim)
        self.conv2 = _make_cbr(embedding_dim, embedding_dim)
        self.conv3 = _make_cbr(embedding_dim, embedding_dim)
        self.conv4 = _make_cbr(embedding_dim, embedding_dim)

        self.dec_blk1 = _MVANetMCRM(embedding_dim, 1, config.mcrm_pool_ratios)
        self.dec_blk2 = _MVANetMCRM(embedding_dim, 1, config.mcrm_pool_ratios)
        self.dec_blk3 = _MVANetMCRM(embedding_dim, 1, config.mcrm_pool_ratios)
        self.dec_blk4 = _MVANetMCRM(embedding_dim, 1, config.mcrm_pool_ratios)

        self.insmask_head = nn.Sequential(
            nn.Conv2d(embedding_dim, 384, kernel_size=3, padding=1),
            nn.BatchNorm2d(384),
            nn.PReLU(),
            nn.Conv2d(384, 384, kernel_size=3, padding=1),
            nn.BatchNorm2d(384),
            nn.PReLU(),
            nn.Conv2d(384, embedding_dim, kernel_size=3, padding=1),
        )
        self.shallow = nn.Sequential(
            nn.Conv2d(3, embedding_dim, kernel_size=3, padding=1)
        )
        self.upsample1 = _make_cbg(embedding_dim, embedding_dim)
        self.upsample2 = _make_cbg(embedding_dim, embedding_dim)
        self.output = nn.Sequential(
            nn.Conv2d(embedding_dim, 1, kernel_size=3, padding=1)
        )
        for module in self.modules():
            if isinstance(module, (nn.ReLU, nn.Dropout)):
                module.inplace = True

    def forward(
        self, images: Float[torch.Tensor, "batch 3 height width"]
    ) -> Float[torch.Tensor, "batch 1 output_height output_width"]:
        """Predict segmentation logits for normalized images."""
        shallow = self.shallow(images)
        global_view = _rescale_to(images, scale_factor=0.5, interpolation="bilinear")
        local_views = _image_to_patches(images)
        backbone_input = torch.cat((local_views, global_view), dim=0)
        patch_tokens, stages = self.backbone(backbone_input)
        patch_height = (backbone_input.shape[-2] + 3) // 4
        patch_width = (backbone_input.shape[-1] + 3) // 4
        patch_features = patch_tokens.transpose(1, 2).reshape(
            patch_tokens.shape[0], patch_tokens.shape[-1], patch_height, patch_width
        )
        features = (patch_features, *stages)

        output5 = self.output5(features[4])
        output4 = self.output4(features[3])
        output3 = self.output3(features[2])
        output2 = self.output2(features[1])
        output1 = self.output1(features[0])

        local5, global5 = output5.split([4, 1], dim=0)
        fused5 = self.multifieldcrossatt(local5, global5)
        output4 = self.conv4(self.dec_blk4(output4 + _resize_as(fused5, output4)))
        output3 = self.conv3(self.dec_blk3(output3 + _resize_as(output4, output3)))
        output2 = self.conv2(self.dec_blk2(output2 + _resize_as(output3, output2)))
        output1 = self.conv1(self.dec_blk1(output1 + _resize_as(output2, output1)))

        local1, global1 = output1.split([4, 1], dim=0)
        merged = _patches_to_image(local1)
        merged = merged + _resize_as(global1, merged)
        logits = self.insmask_head(merged)
        logits = logits + _resize_as(shallow, logits)
        logits = self.upsample1(_rescale_to(logits))
        logits = _rescale_to(logits + _resize_as(shallow, logits))
        return self.output(self.upsample2(logits))


@dataclass
class MVANetOutput(ModelOutput):
    """Logits predicted for each input image."""

    logits: Float[torch.Tensor, "batch 1 height width"]


class MVANetModel(PreTrainedModel):
    """Predict dichotomous object masks from RGB images."""

    config_class = MVANetConfig
    base_model_prefix = "mvanet"
    main_input_name = "pixel_values"
    _tied_weights_keys: ClassVar[list[str]] = []

    def __init__(self, config: MVANetConfig) -> None:
        """Initialize the released architecture from its configuration."""
        super().__init__(config)
        self.all_tied_weights_keys: dict[str, str] = {}
        self.mvanet = MVANetCore(config)

    def forward(
        self, pixel_values: Float[torch.Tensor, "batch 3 height width"]
    ) -> MVANetOutput:
        """Run one forward pass on normalized images."""
        return MVANetOutput(logits=self.mvanet(pixel_values))
