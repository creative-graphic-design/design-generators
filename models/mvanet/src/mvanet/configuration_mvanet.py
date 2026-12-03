"""Configuration for MVANet dichotomous image segmentation."""

from __future__ import annotations

from typing import TypeAlias

from transformers import PretrainedConfig

JSONValue: TypeAlias = (
    str | int | float | bool | None | list["JSONValue"] | dict[str, "JSONValue"]
)


class MVANetConfig(PretrainedConfig):
    """Configuration for the released MVANet architecture."""

    model_type = "mvanet"

    def __init__(self, *, input_size: int = 1024, **kwargs: JSONValue) -> None:
        """Initialize the fixed input dimensions for the released architecture."""
        if input_size != 1024:
            raise ValueError("MVANet requires 1024-pixel square model inputs")

        super().__init__(**kwargs)  # ty: ignore[invalid-argument-type]
        self.input_size = input_size
        self.auto_map = {
            "AutoConfig": "configuration_mvanet.MVANetConfig",
            "AutoModel": "modeling_mvanet.MVANetModel",
        }
