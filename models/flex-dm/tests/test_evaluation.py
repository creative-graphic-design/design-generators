"""CPU tests for per-key Flex-DM evaluation scores."""

from pathlib import Path

import pytest
import torch

from flex_dm.evaluation import _stage_evaluation_assets, evaluate_batches, score_batch
from flex_dm.data import resolve_original_data_dir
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
    assert "elem" in elements
