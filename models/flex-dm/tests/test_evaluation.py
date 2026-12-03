"""CPU tests for per-key Flex-DM evaluation scores."""

import pytest
import torch

from flex_dm.evaluation import evaluate_batches, score_batch
from flex_dm.modeling_flex_dm import FlexDmForMaskedDocumentModeling
from flex_dm.testing import tiny_config


def test_score_batch_uses_reference_cosine_norm_floor() -> None:
    column = {
        "type": "numerical",
        "input_dim": None,
        "shape": (2,),
        "is_sequence": True,
        "primary_label": None,
    }
    labels = {
        "length": torch.tensor([[0]]),
        "embedding": torch.tensor([[[1e-7, 0.0]]]),
    }
    predictions = {"embedding": torch.tensor([[[1.0, 0.0]]])}
    masks = {"embedding": torch.ones((1, 1), dtype=torch.bool)}

    score = score_batch(labels, predictions, masks, {"embedding": column})

    assert score["embedding"].score == pytest.approx(0.55)


def test_evaluate_batches_aligns_keys_with_unequal_batch_and_sequence_sizes() -> None:
    config = tiny_config()
    model = FlexDmForMaskedDocumentModeling(config)
    batch = {
        key: torch.zeros(
            (2, 3, int(column["shape"][-1])),
            dtype=torch.float32 if column["type"] == "numerical" else torch.long,
        )
        for key, column in config.input_columns.items()
    }
    image_type = config.input_columns["image_embedding"]["loss_condition"][
        "mask"
    ].index(True)
    text_type = config.input_columns["text_embedding"]["loss_condition"]["mask"].index(
        True
    )
    batch["type"][0, 0, 0] = image_type
    batch["type"][1, 0, 0] = text_type
    batch["length"] = torch.tensor([[2], [2]])
    all_features = evaluate_batches(model, lambda: [batch], task_mode="all_feat")
    element_batch = {key: value[:1] for key, value in batch.items()}
    elements = evaluate_batches(model, lambda: [element_batch], task_mode="elem")

    assert set(all_features) == {"pos", "attr", "img", "txt"}
    assert all_features["pos"]["left"].denominator == 6
    assert "image_embedding" in all_features["img"]
    assert "elem" in elements
