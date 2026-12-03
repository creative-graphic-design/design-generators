"""CPU checks for Flex-DM validation score aggregation."""

from typing import Literal

import torch
from torch.nn import functional as F

from flex_dm.configuration_flex_dm import FlexDmColumnSpec, FlexDmConfig
from flex_dm.training.lightning_module import _total_score


def _column(
    kind: Literal["categorical", "numerical"],
    width: int = 1,
    *,
    sequence: bool = True,
) -> FlexDmColumnSpec:
    return {
        "type": kind,
        "input_dim": width if kind == "categorical" else None,
        "shape": (width,) if kind == "numerical" else (1,),
        "is_sequence": sequence,
        "primary_label": None,
    }


def _categorical_logits(labels: torch.Tensor, classes: int) -> torch.Tensor:
    return F.one_hot(labels.squeeze(-1), classes).unsqueeze(-2).float()


def test_total_score_applies_masks_conditions_and_empty_mask_rule() -> None:
    columns = {
        "length": _column("categorical", 3, sequence=False),
        "type": _column("categorical", 3),
        "color": {
            **_column("numerical", 2),
            "loss_condition": {"key": "type", "mask": (True, False, True)},
        },
    }
    config = FlexDmConfig(
        dataset_name="crello",
        input_columns=columns,
        attribute_groups={"type": ("type",)},
        max_seq_length=2,
        latent_dim=8,
        num_blocks=0,
    )
    labels = {
        "length": torch.tensor([[2]]),
        "type": torch.tensor([[[0], [1]]]),
        "color": torch.tensor([[[1.0, 0.0], [0.0, 1.0]]]),
    }
    logits = {
        "type": _categorical_logits(labels["type"], 3),
        "color": torch.tensor([[[1.0, 0.0], [1.0, 0.0]]]),
    }
    masks = {
        "type": torch.tensor([[True, False]]),
        "color": torch.tensor([[True, True]]),
    }

    score = _total_score(config, logits, labels, masks, None)

    torch.testing.assert_close(score, torch.tensor(2 / 3))

    masks = {key: torch.zeros_like(value) for key, value in masks.items()}
    torch.testing.assert_close(
        _total_score(config, logits, labels, masks, None), torch.tensor(2 / 3)
    )


def test_rico_position_score_sorts_labels_and_predictions() -> None:
    keys = ("type", "left", "top", "width", "height")
    columns = {
        "length": _column("categorical", 3, sequence=False),
        **{key: _column("categorical", 3) for key in keys},
    }
    config = FlexDmConfig(
        dataset_name="rico",
        input_columns=columns,
        attribute_groups={"type": ("type",), "pos": keys[1:], "attr": ("height",)},
        max_seq_length=2,
        latent_dim=8,
        num_blocks=0,
    )
    labels = {
        "length": torch.tensor([[2]]),
        **{
            key: torch.tensor([[[1], [0]]])
            if key == "type"
            else torch.tensor([[[0], [1]]])
            for key in keys
        },
    }
    predicted = {
        key: torch.tensor([[[0], [1]]]) if key == "type" else torch.tensor([[[1], [0]]])
        for key in keys
    }
    logits = {key: _categorical_logits(value, 3) for key, value in predicted.items()}
    masks = {key: torch.ones((1, 2), dtype=torch.bool) for key in keys}

    score = _total_score(config, logits, labels, masks, torch.tensor([3]))

    torch.testing.assert_close(score, torch.tensor(5 / 6))
