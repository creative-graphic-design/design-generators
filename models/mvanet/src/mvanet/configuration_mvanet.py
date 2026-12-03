"""Configuration for MVANet dichotomous image segmentation."""

from __future__ import annotations

from typing import Literal, TypeAlias, TypedDict, Unpack

import torch
from transformers import PretrainedConfig

SwinArchitecture: TypeAlias = Literal[
    "swin_base_patch4_window12_384",
    "swin_large_patch4_window12_384",
    "swin_tiny_patch4_window7_224",
    "swin_small_patch4_window7_224",
]


class _MVANetConfigKwargs(TypedDict, total=False):
    output_hidden_states: bool
    return_dict: bool
    dtype: str | torch.dtype | None
    chunk_size_feed_forward: int
    is_encoder_decoder: bool
    architectures: list[str] | None
    id2label: dict[int, str] | None
    label2id: dict[str, int] | None
    problem_type: (
        Literal[
            "regression", "single_label_classification", "multi_label_classification"
        ]
        | None
    )


class MVANetConfig(PretrainedConfig):
    """Configuration for the released MVANet architecture."""

    model_type = "mvanet"

    def __init__(
        self,
        *,
        input_size: int = 1024,
        swin_architecture: SwinArchitecture = "swin_base_patch4_window12_384",
        swin_embed_dim: int | None = None,
        swin_depths: tuple[int, int, int, int] | None = None,
        swin_num_heads: tuple[int, int, int, int] | None = None,
        swin_window_size: int | None = None,
        embedding_dim: int = 128,
        mclm_pool_ratios: tuple[int, int, int] = (1, 4, 8),
        mcrm_pool_ratios: tuple[int, int, int] = (2, 4, 8),
        **kwargs: Unpack[_MVANetConfigKwargs],
    ) -> None:
        """Set model dimensions and Swin options for the requested inference size."""
        if input_size < 128 or input_size % 32:
            raise ValueError(
                "MVANet input_size must be a multiple of 32 and at least 128"
            )

        if embedding_dim < 2 or embedding_dim % 2:
            raise ValueError("MVANet embedding_dim must be a positive even number")

        super().__init__(**kwargs)
        self.input_size = input_size
        self.swin_architecture = swin_architecture
        self.swin_embed_dim = swin_embed_dim
        self.swin_depths = swin_depths
        self.swin_num_heads = swin_num_heads
        self.swin_window_size = swin_window_size
        self.embedding_dim = embedding_dim
        self.mclm_pool_ratios = mclm_pool_ratios
        self.mcrm_pool_ratios = mcrm_pool_ratios
        self.auto_map = {
            "AutoConfig": "configuration_mvanet.MVANetConfig",
            "AutoModel": "modeling_mvanet.MVANetModel",
        }
