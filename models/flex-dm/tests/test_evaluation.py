"""CPU tests for per-key Flex-DM evaluation scores."""

import pytest
import torch
from torch.nn.functional import one_hot

from flex_dm.configuration_flex_dm import FlexDmColumnSpec, FlexDmConfig
from flex_dm.data_specs import build_column_specs
from flex_dm.evaluation import (
    _evaluation_tasks,
    _prepare_eval_batch,
    evaluate_batches,
    score_batch,
)
from flex_dm.modeling_flex_dm import FlexDmForMaskedDocumentModeling


def _column(
    kind: str,
    width: int,
    *,
    condition: dict[str, object] | None = None,
) -> FlexDmColumnSpec:
    column: FlexDmColumnSpec = {
        "type": kind,  # type: ignore[typeddict-item]
        "input_dim": width if kind == "categorical" else None,
        "shape": (width,) if kind == "numerical" else (1,),
        "is_sequence": True,
        "primary_label": None,
    }
    if condition is not None:
        column["loss_condition"] = condition  # type: ignore[typeddict-item]
    return column


def _rico_batch(config: FlexDmConfig) -> dict[str, torch.Tensor]:
    return {
        key: torch.zeros(
            (1, 2, int(column["shape"][-1])),
            dtype=torch.float32 if column["type"] == "numerical" else torch.long,
        )
        for key, column in config.input_columns.items()
        if key != "length"
    } | {"length": torch.tensor([[1]])}


def test_score_batch_keeps_original_per_key_scores_and_denominators() -> None:
    """Each key uses its own masked, valid, condition-filtered denominator."""
    columns = {
        "type": _column("categorical", 2),
        "left": _column("categorical", 4),
        "icon": _column(
            "categorical", 3, condition={"key": "type", "mask": (True, False)}
        ),
        "embedding": _column("numerical", 2),
    }
    labels = {
        "length": torch.tensor([[1], [0]]),
        "type": torch.tensor([[[0], [1]], [[1], [0]]]),
        "left": torch.tensor([[[0], [1]], [[2], [0]]]),
        "icon": torch.tensor([[[1], [2]], [[0], [0]]]),
        "embedding": torch.tensor([[[1.0, 0.0], [1.0, 0.0]], [[0.0, 1.0], [0.0, 1.0]]]),
    }
    predictions = {
        "type": one_hot(labels["type"], 2).float() * 4.0,
        "left": one_hot(labels["left"], 4).float() * 4.0,
        "icon": one_hot(labels["icon"], 3).float() * 4.0,
        "embedding": torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]]),
    }
    predictions["type"][1, 1] = torch.tensor([[0.0, 4.0]])
    predictions["icon"][0, 1] = torch.tensor([[4.0, 0.0, 0.0]])
    predictions["icon"][1, 0] = torch.tensor([[4.0, 0.0, 0.0]])
    masks = {key: torch.ones((2, 2), dtype=torch.bool) for key in predictions}

    scores = score_batch(labels, predictions, masks, columns)

    assert set(scores) == {"type", "left", "icon", "embedding"}
    assert scores["type"].denominator == 3
    assert scores["type"].score == 1.0
    assert scores["icon"].denominator == 1
    assert scores["icon"].score == 1.0
    assert scores["embedding"].denominator == 3
    assert scores["embedding"].score == 2.0 / 3.0


def test_evaluation_tasks_excludes_type_from_all_features() -> None:
    groups = {"type": ("type",), "pos": ("left",), "attr": ("icon",)}

    assert _evaluation_tasks("elem", groups) == (("elem", None),)
    assert _evaluation_tasks("all_feat", groups) == (
        ("pos", ("left",)),
        ("attr", ("icon",)),
    )


def test_evaluation_batch_rejects_invalid_element_batch_and_missing_group() -> None:
    columns = {"left": _column("categorical", 4)}
    batch = {
        "length": torch.tensor([[1], [1]]),
        "left": torch.zeros((2, 2, 1), dtype=torch.long),
    }

    with pytest.raises(ValueError, match="batch size of one"):
        _prepare_eval_batch(batch, columns, "elem", None, torch.device("cpu"))


def test_evaluate_batches_runs_rico_all_features_and_element_modes() -> None:
    columns = build_column_specs(dataset_name="rico", vocabulary={})
    config = FlexDmConfig(
        dataset_name="rico",
        id2label={0: "unknown"},
        input_columns=columns,
        max_seq_length=3,
        latent_dim=16,
        num_blocks=1,
        dropout=0.0,
    )
    model = FlexDmForMaskedDocumentModeling(config)
    batch = _rico_batch(config)
    model.train()

    all_features = evaluate_batches(
        model, lambda: [batch], task_mode="all_feat", seed=23
    )
    elements = evaluate_batches(model, lambda: [batch], task_mode="elem")

    assert set(all_features) == {"pos", "attr"}
    assert set(all_features["pos"]) == {"left", "top", "width", "height"}
    assert all(
        score.denominator > 0
        for task in all_features.values()
        for score in task.values()
    )
    assert "elem" in elements
    assert model.training
