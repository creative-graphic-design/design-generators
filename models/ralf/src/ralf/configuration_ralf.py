"""Configuration for RALF checkpoints."""

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, Literal, cast

from transformers import PretrainedConfig

from posgen.common.labels import id2label_for_dataset

RalfDatasetName = Literal["cgl", "cgl_v2", "pku", "pku_posterlayout"]
RalfConfigTaskName = Literal[
    "unconditional",
    "retrieval",
    "content_image",
    "label",
    "label_size",
    "completion",
    "refinement",
    "relation",
    "uncond",
    "c",
    "cwh",
    "chw",
    "partial",
]
RalfTaskName = Literal["uncond", "c", "cwh", "partial", "refinement", "relation"]
RalfLayoutVariable = Literal["label", "width", "height", "center_x", "center_y"]
RalfGeometryKey = Literal["center_x", "center_y", "width", "height"]
RalfReturnTensor = Literal["pt"]
RalfConfigValue = (
    str
    | int
    | float
    | bool
    | None
    | list["RalfConfigValue"]
    | dict[str, "RalfConfigValue"]
)
RalfConfigMetadata = Mapping[str, RalfConfigValue]

RALF_RUNTIME_PATH_KEYS: Final[frozenset[str]] = frozenset(
    {
        "resnet_weights_path",
        "fidnet_weights_path",
    }
)

DEFAULT_VAR_ORDER: Final[tuple[RalfLayoutVariable, ...]] = (
    "label",
    "width",
    "height",
    "center_x",
    "center_y",
)
DEFAULT_SPECIAL_TOKENS: Final[tuple[str, ...]] = ("pad", "bos", "eos")
GEOMETRY_KEYS: Final[tuple[RalfGeometryKey, ...]] = (
    "center_x",
    "center_y",
    "width",
    "height",
)


def _ralf_cache_path(relative_parts: Sequence[str]) -> str | None:
    cache_root = os.environ.get("RALF_CACHE_DIR")
    if not cache_root:
        return None

    return str(Path(cache_root).joinpath(*relative_parts))


class RalfConfig(PretrainedConfig):
    """Configuration carrying RALF architecture and tokenizer metadata.

    Args:
        dataset_name: Poster dataset key, usually `cgl` or `pku_posterlayout`.
        task: Canonical condition type or checkpoint task alias.
        id2label: Dataset-local label vocabulary persisted with the checkpoint.
        max_seq_length: Maximum number of layout elements.
        num_bin: Number of linear geometry bins per variable.
        var_order: Token variable order.
        special_tokens: Special tokens stored after label and geometry tokens.
        geo_quantization: Geometry quantizer name. The converted package supports
            `linear`; conversion records other values for audit.
        is_loc_vocab_shared: Whether geometry variables share one token range.
        d_model: Image encoder hidden size.
        decoder_d_model: Decoder hidden size.
        encoder_layers: Number of image encoder transformer layers.
        decoder_layers: Number of decoder layers.
        num_attention_heads: Number of attention heads.
        dropout: Dropout probability.
        retrieval_backbone: Retrieval backbone name.
        top_k: Number of retrieved examples expected by the checkpoint.
        use_reference_image: Whether retrieved reference images participate in fusion.
        layout_backbone: Layout encoder name.
        freeze_layout_encoder: Whether the layout encoder was frozen.
        fusion: Retrieval fusion variant.
        use_flag_embedding: Whether task flag embeddings are enabled.
        use_multitask: Whether checkpoint was trained as multitask.
        global_task_embedding: Whether global task embedding is enabled.
        relation_size: Maximum number of relation constraints.
        image_channels: Number of image channels consumed by the model.
        image_size: Optional `(height, width)` resize target.
        resnet_weights_path: Optional local initial image-backbone weights.
        fidnet_weights_path: Optional local initial layout-encoder weights.
        sort_order: Processor sort order metadata.
        retrieval_metadata: Retrieval-cache metadata for conversion/parity.
        original_config: Original config serialized as plain data.
        kwargs: Extra `PretrainedConfig` keyword arguments.
    """

    model_type = "ralf"

    def __init__(
        self,
        dataset_name: RalfDatasetName = "cgl",
        task: RalfConfigTaskName = "unconditional",
        id2label: Mapping[int | str, str] | None = None,
        max_seq_length: int = 10,
        num_bin: int = 128,
        var_order: Sequence[RalfLayoutVariable] = DEFAULT_VAR_ORDER,
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
        geo_quantization: str = "linear",
        is_loc_vocab_shared: bool = False,
        d_model: int = 256,
        decoder_d_model: int = 256,
        encoder_layers: int = 6,
        decoder_layers: int = 6,
        num_attention_heads: int = 8,
        dropout: float = 0.1,
        retrieval_backbone: str = "dreamsim",
        saliency_k: int | str = "None",
        top_k: int = 16,
        use_reference_image: bool = False,
        layout_backbone: str = "feature_extractor",
        freeze_layout_encoder: bool = True,
        fusion: str = "concat_cross_attention",
        use_flag_embedding: bool = True,
        use_multitask: bool = False,
        global_task_embedding: bool = False,
        relation_size: int = 10,
        image_channels: int = 4,
        image_size: tuple[int, int] | list[int] | None = None,
        resnet_weights_path: str | None = None,
        fidnet_weights_path: str | None = None,
        sort_order: Sequence[str] = ("label", "lexicographic"),
        retrieval_metadata: RalfConfigMetadata | None = None,
        original_config: RalfConfigMetadata | None = None,
        original_hydra_config: RalfConfigMetadata | None = None,
        **kwargs: str | int | float | bool | None,
    ) -> None:
        """Initialize configuration values."""
        cache_dataset_name = "cgl" if dataset_name.startswith("cgl") else "pku"
        if resnet_weights_path is None:
            resnet_weights_path = _ralf_cache_path(
                ("PRECOMPUTED_WEIGHT_DIR", "resnet50_a1_0-14fe96d1.pth")
            )

        if fidnet_weights_path is None:
            fidnet_weights_path = _ralf_cache_path(
                (
                    "PRECOMPUTED_WEIGHT_DIR",
                    "fidnet",
                    cache_dataset_name,
                    "model_best.pth.tar",
                )
            )

        labels = (
            id2label_for_dataset(dataset_name)
            if id2label is None
            else {int(k): str(v) for k, v in id2label.items()}
        )

        self.dataset_name = dataset_name
        self.task = task
        self.id2label = labels
        self.max_seq_length = int(max_seq_length)
        self.num_bin = int(num_bin)
        self.var_order = tuple(var_order)
        self.special_tokens = tuple(special_tokens)
        self.geo_quantization = geo_quantization
        self.is_loc_vocab_shared = bool(is_loc_vocab_shared)

        self.d_model = int(d_model)
        self.decoder_d_model = int(decoder_d_model)
        self.encoder_layers = int(encoder_layers)
        self.decoder_layers = int(decoder_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.dropout = float(dropout)

        self.retrieval_backbone = retrieval_backbone
        self.saliency_k = saliency_k
        self.top_k = int(top_k)
        self.use_reference_image = bool(use_reference_image)
        self.layout_backbone = layout_backbone
        self.freeze_layout_encoder = bool(freeze_layout_encoder)

        self.fusion = fusion
        self.use_flag_embedding = bool(use_flag_embedding)
        self.use_multitask = bool(use_multitask)
        self.global_task_embedding = bool(global_task_embedding)

        self.relation_size = int(relation_size)
        self.image_channels = int(image_channels)
        self.image_size = tuple(image_size) if image_size is not None else None
        self.resnet_weights_path = resnet_weights_path
        self.fidnet_weights_path = fidnet_weights_path
        self.sort_order = tuple(sort_order)
        self.retrieval_metadata = dict(retrieval_metadata or {})
        self.original_config = dict(original_config or original_hydra_config or {})
        self.original_hydra_config = self.original_config

        pad_token_id = self.special_token_id("pad")
        bos_token_id = self.special_token_id("bos")
        eos_token_id = self.special_token_id("eos")
        kwargs.pop("model_type", None)
        kwargs.pop("id2label", None)
        kwargs.pop("label2id", None)
        kwargs.pop("pad_token_id", None)
        kwargs.pop("bos_token_id", None)
        kwargs.pop("eos_token_id", None)

        super().__init__(
            id2label=self.id2label,
            label2id={label: idx for idx, label in self.id2label.items()},
        )
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        for key, value in kwargs.items():
            setattr(self, key, value)

    def to_dict(self) -> dict[str, RalfConfigValue]:
        """Return portable configuration data without local initialization paths."""
        output = cast(dict[str, RalfConfigValue], super().to_dict())
        for key in RALF_RUNTIME_PATH_KEYS:
            output.pop(key, None)

        return output

    @property
    def num_bbox_tokens(self) -> int:
        """Return the number of geometry tokens."""
        return self.num_bin if self.is_loc_vocab_shared else self.num_bin * 4

    @property
    def vocab_size(self) -> int:
        """Return total autoregressive token vocabulary size."""
        return self.num_labels + self.num_bbox_tokens + len(self.special_tokens)

    @property
    def max_token_length(self) -> int:
        """Return maximum generated token length excluding BOS."""
        return self.max_seq_length * len(self.var_order)

    def special_token_id(self, name: str) -> int:
        """Return the numeric id for a special token name.

        Args:
            name: Special token name without brackets.

        Returns:
            Numeric token id.

        Raises:
            ValueError: If the token is absent from this config.
        """
        if name not in self.special_tokens:
            raise ValueError(f"Unknown special token: {name}")

        return self.num_labels + self.num_bbox_tokens + self.special_tokens.index(name)

    def bbox_token_offset(self, key: RalfLayoutVariable) -> int:
        """Return the first token id for a geometry variable."""
        if key == "label":
            return 0
        if self.is_loc_vocab_shared:
            return self.num_labels
        return self.num_labels + GEOMETRY_KEYS.index(key) * self.num_bin
