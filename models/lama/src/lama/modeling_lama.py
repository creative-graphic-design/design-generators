"""LaMa's Fourier-convolution inpainting generator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch
from jaxtyping import Float, Shaped
from torch import nn
from transformers import PreTrainedModel
from transformers.utils import ModelOutput

from .configuration_lama import LamaConfig


@dataclass
class LamaOutput(ModelOutput):
    """Generator prediction in RGB image space."""

    predicted_image: Float[torch.Tensor, "batch 3 height width"] | None = None


class _FourierUnit(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv_layer = nn.Conv2d(channels * 2, channels * 2, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels * 2)
        self.relu = nn.ReLU(inplace=True)

    def forward(
        self, x: Float[torch.Tensor, "batch channels height width"]
    ) -> Float[torch.Tensor, "batch channels height width"]:
        batch = x.shape[0]
        ffted = torch.fft.rfftn(x, dim=(-2, -1), norm="ortho")
        ffted = torch.stack((ffted.real, ffted.imag), dim=-1)
        ffted = ffted.permute(0, 1, 4, 2, 3).contiguous()
        ffted = ffted.view(batch, -1, *ffted.shape[3:])
        ffted = self.relu(self.bn(self.conv_layer(ffted)))
        ffted = (
            ffted.view(batch, -1, 2, *ffted.shape[-2:])
            .permute(0, 1, 3, 4, 2)
            .contiguous()
        )
        return torch.fft.irfftn(
            torch.complex(ffted[..., 0], ffted[..., 1]),
            s=x.shape[-2:],
            dim=(-2, -1),
            norm="ortho",
        )


class _SpectralTransform(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.downsample = nn.AvgPool2d(2, 2) if stride == 2 else nn.Identity()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 2, 1, bias=False),
            nn.BatchNorm2d(out_channels // 2),
            nn.ReLU(inplace=True),
        )
        self.fu = _FourierUnit(out_channels // 2)
        self.conv2 = nn.Conv2d(out_channels // 2, out_channels, 1, bias=False)

    def forward(
        self, x: Float[torch.Tensor, "batch channels height width"]
    ) -> Float[torch.Tensor, "batch channels height width"]:
        if isinstance(self.downsample, nn.Identity):
            x = self.conv1(x)
        else:
            x = self.conv1(self.downsample(x))

        return self.conv2(x + self.fu(x))


_Branch = nn.Conv2d | _SpectralTransform | nn.Identity
_Activation = nn.BatchNorm2d | nn.ReLU | nn.Identity


def _apply_branch(
    module: _Branch, value: Shaped[torch.Tensor, "batch channels height width"] | int
) -> Shaped[torch.Tensor, "batch output_channels output_height output_width"] | int:
    if isinstance(module, nn.Identity):
        return value

    if isinstance(value, int):
        raise TypeError("LaMa convolution inputs must be tensors")

    return module(value)


def _sum_branches(
    left: Shaped[torch.Tensor, "batch channels height width"] | int,
    right: Shaped[torch.Tensor, "batch channels height width"] | int,
) -> Shaped[torch.Tensor, "batch channels height width"] | int:
    if isinstance(left, torch.Tensor):
        return left + right

    return right + left


def _apply_activation(
    module: _Activation,
    value: Shaped[torch.Tensor, "batch channels height width"] | int,
) -> Shaped[torch.Tensor, "batch channels height width"] | int:
    if isinstance(module, nn.Identity):
        return value

    if isinstance(value, int):
        raise TypeError("LaMa normalization inputs must be tensors")

    return module(value)


class _FourierConvolution(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        ratio_gin: float,
        ratio_gout: float,
        stride: int = 1,
        kernel_size: int = 3,
        padding: int = 1,
    ) -> None:
        super().__init__()
        in_global = int(in_channels * ratio_gin)
        in_local = in_channels - in_global
        out_global = int(out_channels * ratio_gout)
        out_local = out_channels - out_global

        def conv(i: int, o: int) -> nn.Conv2d:
            return nn.Conv2d(
                i,
                o,
                kernel_size,
                stride,
                padding,
                bias=False,
                padding_mode="reflect",
            )

        self.ratio_gout = ratio_gout
        self.convl2l = (
            conv(in_local, out_local) if in_local and out_local else nn.Identity()
        )
        self.convl2g = (
            conv(in_local, out_global) if in_local and out_global else nn.Identity()
        )
        self.convg2l = (
            conv(in_global, out_local) if in_global and out_local else nn.Identity()
        )
        self.convg2g = (
            _SpectralTransform(in_global, out_global, stride)
            if in_global and out_global
            else nn.Identity()
        )

    def forward(
        self,
        x: tuple[
            Shaped[torch.Tensor, "batch local_channels height width"],
            Shaped[torch.Tensor, "batch global_channels height width"] | int,
        ],
    ) -> tuple[
        Shaped[torch.Tensor, "batch local_out_channels output_height output_width"]
        | int,
        Shaped[torch.Tensor, "batch global_out_channels output_height output_width"]
        | int,
    ]:
        x_l, x_g = x
        out_l: Shaped[torch.Tensor, "batch local_out_channels height width"] | int = 0
        out_g: Shaped[torch.Tensor, "batch global_out_channels height width"] | int = 0
        if self.ratio_gout != 1:
            out_l = _sum_branches(
                _apply_branch(self.convl2l, x_l), _apply_branch(self.convg2l, x_g)
            )

        if self.ratio_gout != 0:
            out_g = _sum_branches(
                _apply_branch(self.convl2g, x_l), _apply_branch(self.convg2g, x_g)
            )

        return out_l, out_g


class _FourierBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        ratio_gin: float,
        ratio_gout: float,
        stride: int = 1,
        kernel_size: int = 3,
        padding: int = 1,
    ) -> None:
        super().__init__()
        self.ffc = _FourierConvolution(
            in_channels,
            out_channels,
            ratio_gin=ratio_gin,
            ratio_gout=ratio_gout,
            stride=stride,
            kernel_size=kernel_size,
            padding=padding,
        )
        global_channels = int(out_channels * ratio_gout)
        self.bn_l = (
            nn.BatchNorm2d(out_channels - global_channels)
            if ratio_gout != 1
            else nn.Identity()
        )
        self.bn_g = (
            nn.BatchNorm2d(global_channels) if ratio_gout != 0 else nn.Identity()
        )
        self.act_l = nn.ReLU(inplace=True) if ratio_gout != 1 else nn.Identity()
        self.act_g = nn.ReLU(inplace=True) if ratio_gout != 0 else nn.Identity()

    def forward(
        self,
        x: tuple[
            Shaped[torch.Tensor, "batch local_channels height width"],
            Shaped[torch.Tensor, "batch global_channels height width"] | int,
        ],
    ) -> tuple[
        Shaped[torch.Tensor, "batch local_out_channels output_height output_width"]
        | int,
        Shaped[torch.Tensor, "batch global_out_channels output_height output_width"]
        | int,
    ]:
        x_l, x_g = self.ffc(x)
        return (
            _apply_activation(self.act_l, _apply_activation(self.bn_l, x_l)),
            _apply_activation(self.act_g, _apply_activation(self.bn_g, x_g)),
        )


class _ResidualBlock(nn.Module):
    def __init__(self, channels: int, ratio: float) -> None:
        super().__init__()
        self.conv1 = _FourierBlock(
            channels, channels, ratio_gin=ratio, ratio_gout=ratio
        )
        self.conv2 = _FourierBlock(
            channels, channels, ratio_gin=ratio, ratio_gout=ratio
        )

    def forward(
        self,
        x: tuple[
            Shaped[torch.Tensor, "batch local_channels height width"],
            Shaped[torch.Tensor, "batch global_channels height width"] | int,
        ],
    ) -> tuple[
        Shaped[torch.Tensor, "batch local_channels height width"],
        Shaped[torch.Tensor, "batch global_channels height width"],
    ]:
        x_l, x_g = x
        if not isinstance(x_l, torch.Tensor) or not isinstance(x_g, torch.Tensor):
            raise TypeError("LaMa residual blocks require two tensor inputs")

        y_l, y_g = self.conv2(self.conv1((x_l, x_g)))
        if not isinstance(y_l, torch.Tensor) or not isinstance(y_g, torch.Tensor):
            raise TypeError("LaMa residual blocks require two tensor outputs")

        return x_l + y_l, x_g + y_g


class _ConcatTuple(nn.Module):
    def forward(
        self,
        x: tuple[
            Float[torch.Tensor, "batch local_channels height width"],
            Float[torch.Tensor, "batch global_channels height width"],
        ],
    ) -> Float[torch.Tensor, "batch channels height width"]:
        return torch.cat(x, dim=1)


class _FFCResNetGenerator(nn.Module):
    def __init__(self, config: LamaConfig) -> None:
        super().__init__()
        ngf = config.ngf
        global_ratio = config.global_ratio
        layers: list[nn.Module] = [
            nn.ReflectionPad2d(3),
            _FourierBlock(4, ngf, ratio_gin=0, ratio_gout=0, kernel_size=7, padding=0),
        ]
        for index in range(config.n_downsampling):
            ratio_out = global_ratio if index == config.n_downsampling - 1 else 0
            channels = ngf * 2**index
            layers.append(
                _FourierBlock(
                    channels, channels * 2, ratio_gin=0, ratio_gout=ratio_out, stride=2
                )
            )

        channels = ngf * 2**config.n_downsampling
        layers.extend(
            _ResidualBlock(channels, global_ratio) for _ in range(config.n_blocks)
        )
        layers.append(_ConcatTuple())
        for index in range(config.n_downsampling):
            out_channels = ngf * 2 ** (config.n_downsampling - index - 1)
            layers.extend(
                (
                    nn.ConvTranspose2d(
                        out_channels * 2, out_channels, 3, 2, 1, output_padding=1
                    ),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
            )

        layers.extend((nn.ReflectionPad2d(3), nn.Conv2d(ngf, 3, 7), nn.Sigmoid()))
        self.model = nn.Sequential(*layers)

    def forward(
        self, pixel_values: Float[torch.Tensor, "batch channels height width"]
    ) -> Float[torch.Tensor, "batch channels height width"]:
        x: (
            Shaped[torch.Tensor, "batch channels height width"]
            | tuple[
                Shaped[torch.Tensor, "batch local_channels height width"] | int,
                Shaped[torch.Tensor, "batch global_channels height width"] | int,
            ]
        ) = pixel_values
        for layer in self.model:
            if isinstance(layer, (_FourierBlock, _ResidualBlock)):
                if isinstance(x, torch.Tensor):
                    x = layer((x, 0))
                else:
                    x = layer(x)
            elif isinstance(layer, _ConcatTuple):
                if not isinstance(x, tuple):
                    raise TypeError(
                        "LaMa concatenation requires local and global tensors"
                    )

                x_l, x_g = x
                if not isinstance(x_l, torch.Tensor) or not isinstance(
                    x_g, torch.Tensor
                ):
                    raise TypeError(
                        "LaMa concatenation requires local and global tensors"
                    )

                x = layer((x_l, x_g))
            else:
                if not isinstance(
                    layer,
                    (
                        nn.ReflectionPad2d,
                        nn.Conv2d,
                        nn.ConvTranspose2d,
                        nn.BatchNorm2d,
                        nn.ReLU,
                        nn.Sigmoid,
                    ),
                ):
                    raise TypeError("Unsupported LaMa generator layer")

                if not isinstance(x, torch.Tensor):
                    raise TypeError("LaMa spatial layers require tensor inputs")

                x = layer(x)

        if not isinstance(x, torch.Tensor):
            raise TypeError("LaMa generator must return an image tensor")

        return x


class LamaModel(PreTrainedModel):
    """Run the converted big-lama image generator."""

    config_class = LamaConfig
    main_input_name = "pixel_values"
    _tied_weights_keys: ClassVar[list[str]] = []

    def __init__(self, config: LamaConfig) -> None:
        """Initialize the generator from its saved configuration."""
        super().__init__(config)
        self.generator = _FFCResNetGenerator(config)
        self.post_init()

    def forward(
        self, pixel_values: Float[torch.Tensor, "batch 4 height width"]
    ) -> LamaOutput:
        """Predict masked RGB values from RGB channels concatenated with a mask."""
        return LamaOutput(predicted_image=self.generator(pixel_values))
