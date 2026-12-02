"""Transformers model for BiRefNet image segmentation checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F
from jaxtyping import Float
from laygen.nn.swin_transformer import TimmSwinBackbone
from torch import nn
from torchvision.ops import deform_conv2d
from transformers import PreTrainedModel
from transformers.utils import ModelOutput

from .configuration_birefnet import BiRefNetConfig


@dataclass
class BiRefNetOutput(ModelOutput):
    """Segmentation logits returned by BiRefNet."""

    logits: Float[torch.Tensor, "batch 1 height width"]


class DeformableConv2d(nn.Module):
    """Apply a modulated deformable convolution."""

    def __init__(self, channels: int, output_channels: int, kernel_size: int) -> None:
        """Initialize offset, modulation, and learned convolution layers."""
        super().__init__()
        padding = (kernel_size // 2, kernel_size // 2)
        self.offset_conv = nn.Conv2d(
            channels, 2 * kernel_size**2, kernel_size, padding=padding
        )
        self.modulator_conv = nn.Conv2d(
            channels, kernel_size**2, kernel_size, padding=padding
        )
        self.regular_conv = nn.Conv2d(
            channels, output_channels, kernel_size, padding=padding, bias=False
        )
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(cast(torch.Tensor, self.offset_conv.bias))
        nn.init.zeros_(self.modulator_conv.weight)
        nn.init.zeros_(cast(torch.Tensor, self.modulator_conv.bias))

    def forward(
        self, value: Float[torch.Tensor, "batch channels height width"]
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Apply the learned offsets and modulation mask to the input."""
        offsets = self.offset_conv(value)
        modulation = 2.0 * torch.sigmoid(self.modulator_conv(value))
        return deform_conv2d(
            value,
            offsets,
            self.regular_conv.weight,
            padding=cast(tuple[int, int], self.regular_conv.padding),
            mask=modulation,
        )


class DeformableBranch(nn.Module):
    """Apply a deformable convolution, normalization, and activation."""

    def __init__(
        self, input_channels: int, output_channels: int, kernel_size: int
    ) -> None:
        """Initialize one context branch."""
        super().__init__()
        self.atrous_conv = DeformableConv2d(
            input_channels, output_channels, kernel_size
        )
        self.bn = nn.BatchNorm2d(output_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(
        self, value: Float[torch.Tensor, "batch channels height width"]
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Return the activated branch feature map."""
        return self.relu(self.bn(self.atrous_conv(value)))


class ASPPDeformable(nn.Module):
    """Parallel multi-scale deformable features used by the reference decoder."""

    def __init__(self, channels: int, output_channels: int | None = None) -> None:
        """Initialize parallel context branches and their feature projection."""
        super().__init__()
        branch_channels = 256
        output_channels = output_channels or channels
        self.aspp1 = self._branch(channels, branch_channels, 1)
        self.aspp_deforms = nn.ModuleList(
            [self._branch(channels, branch_channels, size) for size in (1, 3, 7)]
        )
        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(channels, branch_channels, 1, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
        )
        self.conv1 = nn.Conv2d(branch_channels * 5, output_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(output_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.5)

    @staticmethod
    def _branch(
        channels: int, output_channels: int, kernel_size: int
    ) -> DeformableBranch:
        return DeformableBranch(channels, output_channels, kernel_size)

    def forward(
        self, value: Float[torch.Tensor, "batch channels height width"]
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Combine local and pooled context features."""
        branches = [self.aspp1(value)]
        branches.extend(branch(value) for branch in self.aspp_deforms)
        pooled = F.interpolate(
            self.global_avg_pool(value),
            size=value.shape[-2:],
            mode="bilinear",
            align_corners=True,
        )
        return self.dropout(
            self.relu(self.bn1(self.conv1(torch.cat((*branches, pooled), dim=1))))
        )


class BasicDecoderBlock(nn.Module):
    """Convolutional decoder block with deformable context attention."""

    def __init__(self, input_channels: int, output_channels: int) -> None:
        """Initialize a decoder feature transform."""
        super().__init__()
        self.conv_in = nn.Conv2d(input_channels, 64, 3, padding=1)
        self.relu_in = nn.ReLU(inplace=True)
        self.dec_att = ASPPDeformable(64)
        self.conv_out = nn.Conv2d(64, output_channels, 3, padding=1)
        self.bn_in = nn.BatchNorm2d(64)
        self.bn_out = nn.BatchNorm2d(output_channels)

    def forward(
        self, value: Float[torch.Tensor, "batch channels height width"]
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Return a context-enhanced decoder feature map."""
        value = self.relu_in(self.bn_in(self.conv_in(value)))
        return self.bn_out(self.conv_out(self.dec_att(value)))


class SimpleConvs(nn.Module):
    """Project image patches into decoder features."""

    def __init__(self, input_channels: int, output_channels: int) -> None:
        """Initialize the two convolution layers for an image-patch scale."""
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, 64, 3, padding=1)
        self.conv_out = nn.Conv2d(64, output_channels, 3, padding=1)

    def forward(
        self, value: Float[torch.Tensor, "batch channels height width"]
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Project image patches to decoder channels."""
        return self.conv_out(self.conv1(value))


class BasicLateralBlock(nn.Module):
    """Project a Swin feature to the corresponding decoder width."""

    def __init__(self, input_channels: int, output_channels: int) -> None:
        """Initialize the channel projection for one lateral feature."""
        super().__init__()
        self.conv = nn.Conv2d(input_channels, output_channels, 1)

    def forward(
        self, value: Float[torch.Tensor, "batch channels height width"]
    ) -> Float[torch.Tensor, "batch channels height width"]:
        """Project one backbone stage feature."""
        return self.conv(value)


class BiRefNetDecoder(nn.Module):
    """Decode four Swin scales and image patches into mask logits."""

    def __init__(self, channels: tuple[int, int, int, int]) -> None:
        """Initialize the multiscale mask decoder."""
        super().__init__()
        decoder_out = (channels[1], channels[2], channels[3], channels[3] // 2)
        patch_channels = (
            channels[0] // 8,
            channels[0] // 8,
            channels[1] // 8,
            channels[2] // 8,
            channels[3] // 8,
        )
        patch_input = (3072, 768, 192, 48, 3)
        self.ipt_blk5 = SimpleConvs(patch_input[0], patch_channels[0])
        self.ipt_blk4 = SimpleConvs(patch_input[1], patch_channels[0])
        self.ipt_blk3 = SimpleConvs(patch_input[2], patch_channels[2])
        self.ipt_blk2 = SimpleConvs(patch_input[3], patch_channels[3])
        self.ipt_blk1 = SimpleConvs(patch_input[4], patch_channels[4])
        self.decoder_block4 = BasicDecoderBlock(
            channels[0] + patch_channels[0], decoder_out[0]
        )
        self.decoder_block3 = BasicDecoderBlock(
            channels[1] + patch_channels[0], decoder_out[1]
        )
        self.decoder_block2 = BasicDecoderBlock(
            channels[2] + patch_channels[2], decoder_out[2]
        )
        self.decoder_block1 = BasicDecoderBlock(
            channels[3] + patch_channels[3], decoder_out[3]
        )
        self.lateral_block4 = BasicLateralBlock(channels[1], decoder_out[0])
        self.lateral_block3 = BasicLateralBlock(channels[2], decoder_out[1])
        self.lateral_block2 = BasicLateralBlock(channels[3], decoder_out[2])
        self.conv_out1 = nn.Sequential(
            nn.Conv2d(decoder_out[3] + patch_channels[4], 1, 1)
        )
        for suffix, width in zip(("4", "3", "2"), decoder_out[:3], strict=True):
            setattr(self, f"conv_ms_spvn_{suffix}", nn.Conv2d(width, 1, 1))
            setattr(
                self,
                f"gdt_convs_{suffix}",
                nn.Sequential(
                    nn.Conv2d(width, 16, 3, padding=1),
                    nn.BatchNorm2d(16),
                    nn.ReLU(inplace=True),
                ),
            )
            setattr(
                self, f"gdt_convs_pred_{suffix}", nn.Sequential(nn.Conv2d(16, 1, 1))
            )
            setattr(
                self, f"gdt_convs_attn_{suffix}", nn.Sequential(nn.Conv2d(16, 1, 1))
            )

    @staticmethod
    def _patches(
        image: Float[torch.Tensor, "batch channels height width"],
        reference: Float[torch.Tensor, "batch reference_channels ref_height ref_width"],
    ) -> Float[torch.Tensor, "patches patch_channels patch_height patch_width"]:
        grid_h = image.shape[-2] // reference.shape[-2]
        grid_w = image.shape[-1] // reference.shape[-1]
        batch, channels, height, width = image.shape
        return (
            image.reshape(
                batch, channels, grid_h, height // grid_h, grid_w, width // grid_w
            )
            .permute(0, 1, 2, 4, 3, 5)
            .reshape(
                batch,
                channels * grid_h * grid_w,
                height // grid_h,
                width // grid_w,
            )
        )

    def forward(
        self,
        image: Float[torch.Tensor, "batch channels height width"],
        stages: tuple[Float[torch.Tensor, "batch channels height width"], ...],
        deepest: Float[torch.Tensor, "batch channels height width"],
    ) -> Float[torch.Tensor, "batch 1 height width"]:
        """Decode the four backbone stages and their matching image patches."""
        x1, x2, x3, _ = stages
        x4 = deepest
        p4 = self.decoder_block4(
            torch.cat(
                (
                    x4,
                    self.ipt_blk5(
                        F.interpolate(
                            self._patches(image, x4),
                            size=x4.shape[-2:],
                            mode="bilinear",
                            align_corners=True,
                        )
                    ),
                ),
                dim=1,
            )
        )
        # Gate each decoder feature as the reference does before the next merge.
        p4 = (
            p4
            * cast(nn.Sequential, self.gdt_convs_attn_4)(
                cast(nn.Sequential, self.gdt_convs_4)(p4)
            ).sigmoid()
        )

        p3_input = F.interpolate(
            p4, size=x3.shape[-2:], mode="bilinear", align_corners=True
        ) + self.lateral_block4(x3)
        p3 = self.decoder_block3(
            torch.cat(
                (
                    p3_input,
                    self.ipt_blk4(
                        F.interpolate(
                            self._patches(image, p3_input),
                            size=p3_input.shape[-2:],
                            mode="bilinear",
                            align_corners=True,
                        )
                    ),
                ),
                dim=1,
            )
        )
        p3 = (
            p3
            * cast(nn.Sequential, self.gdt_convs_attn_3)(
                cast(nn.Sequential, self.gdt_convs_3)(p3)
            ).sigmoid()
        )

        p2_input = F.interpolate(
            p3, size=x2.shape[-2:], mode="bilinear", align_corners=True
        ) + self.lateral_block3(x2)
        p2 = self.decoder_block2(
            torch.cat(
                (
                    p2_input,
                    self.ipt_blk3(
                        F.interpolate(
                            self._patches(image, p2_input),
                            size=p2_input.shape[-2:],
                            mode="bilinear",
                            align_corners=True,
                        )
                    ),
                ),
                dim=1,
            )
        )
        p2 = (
            p2
            * cast(nn.Sequential, self.gdt_convs_attn_2)(
                cast(nn.Sequential, self.gdt_convs_2)(p2)
            ).sigmoid()
        )

        p1_input = F.interpolate(
            p2, size=x1.shape[-2:], mode="bilinear", align_corners=True
        ) + self.lateral_block2(x1)
        p1 = F.interpolate(
            self.decoder_block1(
                torch.cat(
                    (
                        p1_input,
                        self.ipt_blk2(
                            F.interpolate(
                                self._patches(image, p1_input),
                                size=p1_input.shape[-2:],
                                mode="bilinear",
                                align_corners=True,
                            )
                        ),
                    ),
                    dim=1,
                )
            ),
            size=image.shape[-2:],
            mode="bilinear",
            align_corners=True,
        )
        return self.conv_out1(
            torch.cat(
                (
                    p1,
                    self.ipt_blk1(
                        F.interpolate(
                            self._patches(image, p1),
                            size=p1.shape[-2:],
                            mode="bilinear",
                            align_corners=True,
                        )
                    ),
                ),
                dim=1,
            )
        )


class BiRefNetModel(PreTrainedModel):
    """Predict an image mask from normalized RGB tensors."""

    config_class = BiRefNetConfig
    main_input_name = "pixel_values"

    def __init__(self, config: BiRefNetConfig) -> None:
        """Initialize the Swin encoder and segmentation decoder."""
        super().__init__(config)
        self.backbone = TimmSwinBackbone(
            config.backbone, mask_value=float("-inf"), image_size=config.image_size
        )
        dimensions = self.backbone.model.num_features
        channels = (dimensions * 2, dimensions, dimensions // 2, dimensions // 4)
        self.squeeze_module = nn.Sequential(
            BasicDecoderBlock(sum(channels), channels[0])
        )
        self.decoder = BiRefNetDecoder(channels)
        self.post_init()

    def forward(
        self,
        pixel_values: Float[torch.Tensor, "batch 3 height width"],
        return_dict: bool | None = None,
    ) -> BiRefNetOutput | tuple[Float[torch.Tensor, "batch 1 height width"]]:
        """Return mask logits for normalized RGB image tensors."""
        _, stages = self.backbone(pixel_values)
        half_size = (pixel_values.shape[-2] // 2, pixel_values.shape[-1] // 2)
        half_image = F.interpolate(
            pixel_values, size=half_size, mode="bilinear", align_corners=True
        )
        _, half_stages = self.backbone(half_image)
        combined_stages = tuple(
            torch.cat(
                (
                    stage,
                    F.interpolate(
                        half_stage,
                        size=stage.shape[-2:],
                        mode="bilinear",
                        align_corners=True,
                    ),
                ),
                dim=1,
            )
            for stage, half_stage in zip(stages, half_stages, strict=True)
        )
        x1, x2, x3, x4 = combined_stages
        context = torch.cat(
            (
                F.interpolate(
                    x1, size=x4.shape[-2:], mode="bilinear", align_corners=True
                ),
                F.interpolate(
                    x2, size=x4.shape[-2:], mode="bilinear", align_corners=True
                ),
                F.interpolate(
                    x3, size=x4.shape[-2:], mode="bilinear", align_corners=True
                ),
                x4,
            ),
            dim=1,
        )
        deepest = self.squeeze_module(context)
        logits = self.decoder(pixel_values, combined_stages, deepest)
        if return_dict is False:
            return (logits,)

        return BiRefNetOutput(logits=logits)
