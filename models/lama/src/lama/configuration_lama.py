"""Configuration for the released LaMa inpainting checkpoint."""

from __future__ import annotations

from typing import Literal, TypedDict, Unpack

import torch
from transformers import PretrainedConfig


class _LamaConfigKwargs(TypedDict, total=False):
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


class LamaConfig(PretrainedConfig):
    """Configure the big-lama generator architecture."""

    model_type = "lama"

    def __init__(
        self,
        *,
        ngf: int = 64,
        n_downsampling: int = 3,
        n_blocks: int = 18,
        modulo: int = 8,
        global_ratio: float = 0.75,
        checkpoint_sha256: str | None = None,
        source_checkpoint_revision: str | None = None,
        **kwargs: Unpack[_LamaConfigKwargs],
    ) -> None:
        """Initialize architecture and image-padding settings."""
        if min(ngf, n_downsampling, modulo) <= 0 or n_blocks < 0:
            raise ValueError("channel, depth, and modulo settings must be positive")

        super().__init__(**kwargs)
        self.ngf = ngf
        self.n_downsampling = n_downsampling
        self.n_blocks = n_blocks
        self.modulo = modulo
        self.global_ratio = global_ratio
        self.checkpoint_sha256 = checkpoint_sha256
        self.source_checkpoint_revision = source_checkpoint_revision
