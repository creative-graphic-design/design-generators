"""CPU tests for per-key Flex-DM evaluation scores."""

import math
from pathlib import Path

import pytest
import torch

from flex_dm import evaluation
from flex_dm.evaluation import (
    _capture_prediction_outputs,
    _stage_evaluation_assets,
    evaluate_batches,
    score_batch,
)
from flex_dm.data import resolve_original_data_dir
from flex_dm.data_specs import build_column_specs
from flex_dm.modeling_flex_dm import FlexDmForMaskedDocumentModeling
from flex_dm.testing import tiny_config


def test_evaluation_assets_are_isolated_by_resolved_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    asset_dirs = [tmp_path / name for name in ("first", "second")]
    source_dirs: list[Path] = []
    for asset_dir in asset_dirs:
        source_dir = asset_dir / "data" / "crello" / "crello"
        source_dir.mkdir(parents=True)
        source_dirs.append(source_dir)
        for name in ("test-000.tfrecord", "count.json", "vocabulary.json"):
            (source_dir / name).touch()
    staged_dirs = [_stage_evaluation_assets(path, "crello") for path in asset_dirs]

    assert all(
        (staged / "test-000.tfrecord").resolve()
        == (source / "test-000.tfrecord").resolve()
        for source, staged in zip(source_dirs, staged_dirs, strict=True)
    )


def test_original_data_dir_error_names_expected_path_and_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError) as error:
        resolve_original_data_dir(tmp_path, "crello")

    assert str(error.value) == (
        "could not find original Flex-DM dataset files under "
        f"{tmp_path / 'data' / 'crello' / 'crello'}; expected count.json, "
        "vocabulary.json, and at least one TFRecord shard"
    )


def test_score_batch_uses_reference_cosine_norm_floor() -> None:
    column = {"type": "numerical", "is_sequence": True}
    labels = {
        "length": torch.tensor([[0]]),
        "embedding": torch.tensor([[[1e-7, 0.0]]]),
    }
    predictions = {"embedding": torch.tensor([[[1.0, 0.0]]])}
    masks = {"embedding": torch.ones((1, 1), dtype=torch.bool)}

    score = score_batch(labels, predictions, masks, {"embedding": column})

    assert score["embedding"].score == pytest.approx(0.55)


def test_prediction_capture_broadcasts_mask_over_each_field_shape() -> None:
    config = tiny_config()
    assert config.input_columns["color"]["shape"] == (3,)
    mask = torch.eye(10, dtype=torch.bool)
    left_logits = torch.zeros((10, 10, 3))
    left_logits[..., 0] = 1.0
    color_logits = torch.zeros((10, 10, 3, 2))
    color_logits[..., 1] = 1.0
    embedding_logits = torch.ones((10, 10, 4))
    logits = {
        "left": left_logits,
        "color": color_logits,
        "image_embedding": embedding_logits,
    }
    labels = {
        "left": torch.ones((10, 10, 1), dtype=torch.long),
        "color": torch.full((10, 10, 3), 2, dtype=torch.long),
        "image_embedding": torch.full((10, 10, 4), 9.0),
    }
    masks = {key: mask for key in logits}

    with pytest.raises(
        RuntimeError,
        match=(
            r"size of tensor a \(10\) must match the size of tensor b \(3\) "
            r"at non-singleton dimension 2"
        ),
    ):
        torch.where(mask, color_logits.argmax(dim=-1), labels["color"])

    outputs = _capture_prediction_outputs(logits, labels, masks, config.input_columns)

    assert outputs["left"][0] == [0, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    assert outputs["color"][0][0] == [1, 1, 1]
    assert outputs["color"][0][1] == [2, 2, 2]
    assert outputs["image_embedding"][0][0] == [1.0, 1.0, 1.0, 1.0]
    assert outputs["image_embedding"][0][1] == [9.0, 9.0, 9.0, 9.0]

    rico_columns = build_column_specs(dataset_name="rico", vocabulary={})
    assert rico_columns["type"]["shape"] == (1,)
    rico_outputs = _capture_prediction_outputs(
        {"type": torch.tensor([[[[0.0, 1.0, 0.0]], [[0.0, 0.0, 1.0]]]])},
        {"type": torch.tensor([[[2], [2]]])},
        {"type": torch.tensor([[True, False]])},
        rico_columns,
    )

    assert rico_outputs["type"] == [[[1], [2]]]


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
    batch["type"][0, 0, 0] = image_type
    batch["length"] = torch.tensor([[2], [2]])
    all_features = evaluate_batches(
        model, lambda: [batch], task_mode="all_feat", prediction_callback=print
    )
    element_batch = {key: value[:1] for key, value in batch.items()}
    elements = evaluate_batches(model, lambda: [element_batch], task_mode="elem")

    assert set(all_features) == {"pos", "attr", "img", "txt"}
    assert all_features["pos"]["left"].denominator == 6
    assert "image_embedding" in all_features["img"]
    assert all_features["img"]["text_embedding"].denominator == 0
    assert math.isnan(all_features["img"]["text_embedding"].score)
    assert "elem" in elements


def test_rico_positions_sort_only_in_standalone_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tiny_config()
    config.dataset_name = "rico"
    config.attribute_groups = {"pos": ("left", "top", "width", "height")}
    model = FlexDmForMaskedDocumentModeling(config)
    batch = {
        key: torch.zeros(
            (2, 3, int(column["shape"][-1])),
            dtype=torch.float32 if column["type"] == "numerical" else torch.long,
        )
        for key, column in config.input_columns.items()
    }
    batch["length"] = torch.tensor([[1], [1]])
    batch["left"][:, :, 0] = torch.tensor([[0, 1, 2], [1, 2, 0]])
    score_inputs = []

    def record_score(labels, predictions, masks, input_columns):
        score_inputs.append(labels["left"][:, :, 0].tolist())
        return {}

    monkeypatch.setattr(evaluation, "score_batch", record_score)
    monkeypatch.setattr(
        evaluation,
        "_sort_indices",
        lambda values, columns, lengths, *, from_logits: torch.tensor(
            [[1, 0, 2], [1, 0, 2]]
        ),
    )

    evaluate_batches(model, lambda: [batch], task_mode="all_feat")
    assert score_inputs.pop() == [[0, 1, 2], [1, 2, 0]]

    evaluate_batches(model, lambda: [batch], task_mode="pos")
    assert score_inputs.pop() == [[1, 0, 2], [2, 1, 0]]
