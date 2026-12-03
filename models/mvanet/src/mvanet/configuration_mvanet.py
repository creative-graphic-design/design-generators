"""Configuration for MVANet dichotomous image segmentation."""

from __future__ import annotations

from dataclasses import field
from os import PathLike
from typing import ClassVar, Literal, Self, TypeAlias

import torch
from huggingface_hub.dataclasses import strict
from transformers import PretrainedConfig

SwinArchitecture: TypeAlias = Literal[
    "swin_base_patch4_window12_384",
    "swin_large_patch4_window12_384",
    "swin_tiny_patch4_window7_224",
    "swin_small_patch4_window7_224",
]
_JSONValue: TypeAlias = (
    str | int | float | bool | None | list["_JSONValue"] | dict[str, "_JSONValue"]
)
_ConfigValue: TypeAlias = (
    _JSONValue
    | torch.dtype
    | PathLike[str]
    | tuple["_ConfigValue", ...]
    | PretrainedConfig
)


def _validate_input_size(value: int) -> None:
    if value < 128 or value % 32:
        raise ValueError("MVANet input_size must be a multiple of 32 and at least 128")


def _validate_embedding_dim(value: int) -> None:
    if value < 2 or value % 2:
        raise ValueError("MVANet embedding_dim must be a positive even number")


def _four_ints_from_config(value: _ConfigValue) -> tuple[int, int, int, int] | None:
    if not isinstance(value, list) or len(value) != 4:
        return None

    values: list[int] = []
    for item in value:
        if not isinstance(item, int) or isinstance(item, bool):
            return None

        values.append(item)

    return values[0], values[1], values[2], values[3]


def _three_ints_from_config(value: _ConfigValue) -> tuple[int, int, int] | None:
    if not isinstance(value, list) or len(value) != 3:
        return None

    values: list[int] = []
    for item in value:
        if not isinstance(item, int) or isinstance(item, bool):
            return None

        values.append(item)

    return values[0], values[1], values[2]


@strict(accept_kwargs=True)
class MVANetConfig(PretrainedConfig):
    """Configuration for the released MVANet architecture."""

    model_type: ClassVar[str] = "mvanet"

    input_size: int = 1024
    swin_architecture: SwinArchitecture = "swin_base_patch4_window12_384"
    swin_embed_dim: int | None = None
    swin_depths: tuple[int, int, int, int] | None = None
    swin_num_heads: tuple[int, int, int, int] | None = None
    swin_window_size: int | None = None
    embedding_dim: int = 128
    mclm_pool_ratios: tuple[int, int, int] = (1, 4, 8)
    mcrm_pool_ratios: tuple[int, int, int] = (2, 4, 8)
    auto_map: dict[str, str] = field(
        default_factory=lambda: {
            "AutoConfig": "configuration_mvanet.MVANetConfig",
            "AutoModel": "modeling_mvanet.MVANetModel",
        }
    )

    @classmethod
    def from_dict(
        cls: type[Self],
        config_dict: dict[str, _ConfigValue],
        **kwargs: _ConfigValue,
    ) -> Self:
        """Normalize JSON arrays for fixed-size MVANet tuple settings."""
        normalized = dict(config_dict)
        for key in ("swin_depths", "swin_num_heads"):
            value = normalized.get(key)
            if value is not None:
                converted = _four_ints_from_config(value)
                if converted is not None:
                    normalized[key] = converted

        for key in ("mclm_pool_ratios", "mcrm_pool_ratios"):
            value = normalized.get(key)
            if value is not None:
                converted = _three_ints_from_config(value)
                if converted is not None:
                    normalized[key] = converted

        return super().from_dict(normalized, **kwargs)

    def validate_input_size(self) -> None:
        """Require the input size to match the model's spatial constraints."""
        _validate_input_size(self.input_size)

    def validate_embedding_dim(self) -> None:
        """Require an even positive feature dimension."""
        _validate_embedding_dim(self.embedding_dim)
