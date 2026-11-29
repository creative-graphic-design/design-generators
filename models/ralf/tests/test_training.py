"""Unit tests for package-local RALF training contracts."""

from __future__ import annotations

import tomllib
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import TypedDict, cast

import pytest
import torch
import yaml
from jaxtyping import Shaped
from PIL import Image

lightning = pytest.importorskip("lightning")

from lightning.pytorch import Trainer  # noqa: E402

from ralf import RalfConfig, RalfForConditionalLayoutGeneration  # noqa: E402
from ralf.training.config import RalfTrainingStage  # noqa: E402
from ralf.training.datamodule import (  # noqa: E402
    RalfDataModule,
    RalfSampleValue,
    RalfTrainingDataset,
    _as_image,
    _normalize_for_config,
    collate_training_batch,
    _sorted_layout,
    encode_training_sample,
)
from ralf.tokenization_ralf import RalfLayoutTokenizer  # noqa: E402
from ralf.training.lightning_module import RalfTrainingModule  # noqa: E402


class _OptimizerConfig(TypedDict):
    optimizer: torch.optim.Optimizer
    lr_scheduler: torch.optim.lr_scheduler.LRScheduler


def _small_config(*, max_seq_length: int = 2, top_k: int = 1) -> RalfConfig:
    return RalfConfig(
        dataset_name="cgl",
        max_seq_length=max_seq_length,
        num_bin=8,
        d_model=32,
        decoder_d_model=32,
        encoder_layers=1,
        decoder_layers=1,
        num_attention_heads=4,
        top_k=top_k,
    )


def _sample(
    sample_id: str = "sample-0",
) -> dict[str, RalfSampleValue | Shaped[torch.Tensor, ...]]:
    return {
        "id": sample_id,
        "image": torch.zeros(3, 64, 64),
        "saliency": torch.zeros(1, 64, 64),
        "label": [0],
        "center_x": [0.5],
        "center_y": [0.5],
        "width": [0.25],
        "height": [0.25],
    }


def test_training_cache_paths_resolve_from_ralf_cache_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("RALF_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("RALF_DATA_ROOT", str(cache_dir / "dataset"))

    config = RalfConfig(dataset_name="cgl")
    data = RalfDataModule(config=config)

    assert config.resnet_weights_path == str(
        cache_dir / "PRECOMPUTED_WEIGHT_DIR" / "resnet50_a1_0-14fe96d1.pth"
    )
    assert config.fidnet_weights_path == str(
        cache_dir / "PRECOMPUTED_WEIGHT_DIR" / "fidnet" / "cgl" / "model_best.pth.tar"
    )
    assert data.data_root == str(cache_dir / "dataset")
    assert data.retrieval_index_path == str(
        cache_dir
        / "PRECOMPUTED_WEIGHT_DIR"
        / "retrieval_indexes"
        / "cgl_train_dreamsim_wo_head_table_between_dataset_indexes_top_k32.pt"
    )
    assert data.validation_retrieval_index_path == str(
        cache_dir
        / "PRECOMPUTED_WEIGHT_DIR"
        / "retrieval_indexes"
        / "cgl_val_dreamsim_wo_head_table_between_dataset_indexes_top_k32.pt"
    )


def test_explicit_training_cache_paths_override_ralf_cache_dir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RALF_CACHE_DIR", "/unused/cache")
    config = RalfConfig(
        resnet_weights_path="explicit-resnet.pth",
        fidnet_weights_path="explicit-fidnet.pth",
    )

    data = RalfDataModule(
        config=config,
        retrieval_index_path="explicit-train.pt",
        validation_retrieval_index_path="explicit-validation.pt",
    )

    assert config.resnet_weights_path == "explicit-resnet.pth"
    assert config.fidnet_weights_path == "explicit-fidnet.pth"
    assert data.retrieval_index_path == "explicit-train.pt"
    assert data.validation_retrieval_index_path == "explicit-validation.pt"


def test_training_cache_paths_require_ralf_cache_dir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RALF_CACHE_DIR", raising=False)

    with pytest.raises(ValueError, match="RALF_CACHE_DIR"):
        RalfDataModule(config=_small_config())


def test_cgl_label_s5_config_matches_the_recorded_recipe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RALF_CACHE_DIR", raising=False)
    config_path = (
        Path(__file__).parents[1] / "configs" / "training" / "cgl-label-s5.yaml"
    )
    config = cast(dict[str, object], yaml.safe_load(config_path.read_text()))
    trainer = cast(dict[str, object], config["trainer"])
    model = cast(dict[str, object], config["model"])
    model_args = cast(dict[str, object], model["init_args"])
    model_config = cast(dict[str, object], model_args["config"])
    model_config_args = cast(dict[str, object], model_config["init_args"])
    data = cast(dict[str, object], config["data"])
    data_args = cast(dict[str, object], data["init_args"])
    data_config = cast(dict[str, object], data_args["config"])
    data_config_args = cast(dict[str, object], data_config["init_args"])

    assert config["seed_everything"] == 1
    assert trainer["max_epochs"] == 50
    assert trainer["gradient_clip_val"] == 0.1
    assert trainer["deterministic"] == "warn"
    assert trainer["log_every_n_steps"] == 1
    assert model_config_args["dataset_name"] == "cgl"
    assert model_config_args["task"] == "label"
    assert model_config_args["resnet_weights_path"] is None
    assert model_config_args["fidnet_weights_path"] is None
    assert model_args["learning_rate"] == 0.0001
    assert model_args["weight_decay"] == 0.0001
    assert model_args["clip_max_norm"] == 0.1
    assert model_args["epochs"] == 50
    assert model_args["scheduler"] == "multi_step"
    assert model_args["scheduler_milestones"] == [0.7]
    assert model_args["condition_type"] == "label"
    assert data_config_args["dataset_name"] == "cgl"
    assert data_config_args["resnet_weights_path"] is None
    assert data_config_args["fidnet_weights_path"] is None
    assert data_args["data_root"] is None
    assert data_args["retrieval_index_path"] is None
    assert data_args["validation_retrieval_index_path"] is None
    assert data_args["batch_size"] == 32
    assert data_args["num_workers"] == 4

    training_module = RalfTrainingModule(
        config=_small_config(),
        learning_rate=cast(float, model_args["learning_rate"]),
        weight_decay=cast(float, model_args["weight_decay"]),
        clip_max_norm=cast(float, model_args["clip_max_norm"]),
        epochs=cast(int, model_args["epochs"]),
        scheduler=cast(str, model_args["scheduler"]),
        scheduler_milestones=tuple(
            cast(list[float], model_args["scheduler_milestones"])
        ),
        condition_type=cast(str, model_args["condition_type"]),
    )
    optimizer_config = cast(dict[str, object], training_module.configure_optimizers())
    optimizer = cast(torch.optim.AdamW, optimizer_config["optimizer"])
    scheduler = cast(
        torch.optim.lr_scheduler.MultiStepLR, optimizer_config["lr_scheduler"]
    )

    assert isinstance(optimizer, torch.optim.AdamW)
    assert optimizer.defaults["lr"] == 0.0001
    assert any(group["weight_decay"] == 0.0001 for group in optimizer.param_groups)
    assert scheduler.milestones == {35: 1}
    assert training_module.clip_max_norm == 0.1


def test_package_declares_runtime_jaxtyping_dependency() -> None:
    package = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())

    assert "jaxtyping>=0.3" in package["project"]["dependencies"]


def test_training_stage_order_is_strict() -> None:
    assert tuple(RalfTrainingStage) == (
        RalfTrainingStage.s0,
        RalfTrainingStage.s1,
        RalfTrainingStage.s2,
        RalfTrainingStage.s3,
        RalfTrainingStage.s4,
        RalfTrainingStage.s5,
    )
    assert tuple(stage.value for stage in RalfTrainingStage) == tuple(
        stage.name for stage in RalfTrainingStage
    )


def test_training_image_normalization_and_channel_adaptation() -> None:
    grayscale = _as_image(torch.full((2, 2), 255), channels=3)
    assert grayscale.shape == (3, 2, 2)
    assert torch.allclose(grayscale, torch.ones_like(grayscale))

    pil_image = _as_image(Image.new("L", (2, 2), color=128), channels=1)
    assert pil_image.shape == (1, 2, 2)
    assert torch.allclose(pil_image, torch.full_like(pil_image, 128 / 255))

    expanded = _as_image(torch.ones(1, 2, 2), channels=3)
    truncated = _as_image(torch.ones(4, 2, 2), channels=3)
    assert expanded.shape == (3, 2, 2)
    assert truncated.shape == (3, 2, 2)

    with pytest.raises(TypeError, match="tensor or PIL image"):
        _as_image("not-an-image", channels=2)

    with pytest.raises(ValueError, match="2 or 3 dimensions"):
        _as_image(torch.ones(1, 2, 2, 2), channels=1)


def test_training_normalization_maps_configured_string_labels() -> None:
    config = _small_config(max_seq_length=2, top_k=1)
    config.id2label = {0: "logo", 1: "text"}
    sample = {
        "label": ["text"],
        "center_x": [0.5],
        "center_y": [0.5],
        "width": [0.2],
        "height": [0.2],
    }

    normalized = _normalize_for_config(sample, config)

    assert normalized["labels"].tolist() == [1]

    config.id2label = None
    with pytest.raises(RuntimeError, match="id2label"):
        _normalize_for_config(sample, config)


def test_encode_training_sample_matches_teacher_forcing_contract() -> None:
    config = RalfConfig(
        dataset_name="cgl",
        max_seq_length=2,
        num_bin=8,
        d_model=32,
        decoder_d_model=32,
        encoder_layers=1,
        decoder_layers=1,
        num_attention_heads=4,
        top_k=1,
    )
    sample = {
        "id": "sample-0",
        "image": torch.zeros(3, 64, 64),
        "saliency": torch.zeros(1, 64, 64),
        "label": [0],
        "center_x": [0.5],
        "center_y": [0.5],
        "width": [0.25],
        "height": [0.25],
    }
    encoded = encode_training_sample(
        sample,
        config=config,
        retrieval_indexes=[0],
        retrieval_samples=[sample],
    )
    assert encoded["input_ids"].shape == (config.max_token_length,)
    assert encoded["labels"].shape == (config.max_token_length,)
    assert encoded["attention_mask"].shape == (config.max_token_length,)
    assert encoded["pixel_values"].shape == (3, 64, 64)
    assert encoded["saliency"].shape == (1, 64, 64)
    indexes = encoded["retrieved"].indexes
    assert indexes is not None
    assert indexes.tolist() == [[0]]
    assert encoded["sample_id"] == "sample-0"


def test_relation_training_preserves_ids_and_loads_relationship_table(
    tmp_path: Path,
) -> None:
    config = _small_config(max_seq_length=2, top_k=1)
    table = {
        "sample-0": [["logo", "left", "larger", "text", "A"]],
    }
    table_path = tmp_path / "relationships.pt"
    torch.save(table, table_path)
    encoded = encode_training_sample(
        _sample(),
        config=config,
        retrieval_indexes=[0],
        retrieval_samples=[_sample()],
    )
    batch = collate_training_batch([encoded])
    module = RalfTrainingModule(
        config=config,
        model=RalfForConditionalLayoutGeneration(config),
        condition_type="relation",
        relationship_table_path=str(table_path),
    )

    condition = module._condition_kwargs(batch)

    assert batch["sample_ids"] == ["sample-0"]
    assert condition["sample_ids"] == ["sample-0"]
    assert module.model.preprocessor.relationship_table == table


def test_relation_training_requires_relationship_table() -> None:
    config = _small_config(max_seq_length=2, top_k=1)

    with pytest.raises(ValueError, match="relationship table"):
        RalfTrainingModule(config=config, condition_type="relation")


def test_relation_training_requires_sample_ids() -> None:
    config = _small_config(max_seq_length=2, top_k=1)
    sample = _sample()
    sample.pop("id")
    config.task = "relation"
    dataset = RalfTrainingDataset(
        samples=[sample],
        config=config,
        retrieval_table={0: [0]},
        retrieval_samples=[_sample()],
    )

    with pytest.raises(KeyError, match="id"):
        dataset[0]


def test_relation_condition_requires_batch_sample_ids(tmp_path: Path) -> None:
    config = _small_config(max_seq_length=2, top_k=1)
    table = {"sample-0": [["logo", "left", "larger", "text", "A"]]}
    table_path = tmp_path / "relationships.pt"
    torch.save(table, table_path)
    encoded = encode_training_sample(
        _sample(),
        config=config,
        retrieval_indexes=[0],
        retrieval_samples=[_sample()],
    )
    batch = collate_training_batch([encoded])
    batch.pop("sample_ids")
    module = RalfTrainingModule(
        config=config,
        model=RalfForConditionalLayoutGeneration(config),
        condition_type="relation",
        relationship_table_path=str(table_path),
    )

    with pytest.raises(KeyError, match="sample_ids"):
        module._condition_kwargs(batch)


def test_label_condition_uses_full_sequence_before_decoder_shift() -> None:
    """Mirror vendor preprocessing: condition on full layout, then shift targets."""
    config = _small_config(max_seq_length=2, top_k=1)
    sample = _sample()
    encoded = encode_training_sample(
        sample,
        config=config,
        retrieval_indexes=[0],
        retrieval_samples=[sample],
    )
    batch = collate_training_batch([encoded])
    module = RalfTrainingModule(
        config=config,
        model=RalfForConditionalLayoutGeneration(config),
        condition_type="label",
    )

    expected = RalfLayoutTokenizer(config).encode_layout(
        labels=batch["layout_labels"],
        bbox=batch["layout_bbox"],
        mask=batch["layout_mask"],
    )
    condition = module._condition_kwargs(batch)

    assert torch.equal(condition["constraint_input_ids"], expected["input_ids"])
    assert torch.equal(condition["constraint_mask"], expected["attention_mask"])
    assert torch.equal(batch["input_ids"], expected["input_ids"][:, :-1])
    assert torch.equal(batch["labels"], expected["input_ids"][:, 1:])


def test_label_size_condition_uses_full_sequence_before_decoder_shift() -> None:
    config = _small_config(max_seq_length=2, top_k=1)
    sample = _sample()
    encoded = encode_training_sample(
        sample,
        config=config,
        retrieval_indexes=[0],
        retrieval_samples=[sample],
    )
    batch = collate_training_batch([encoded])
    module = RalfTrainingModule(
        config=config,
        model=RalfForConditionalLayoutGeneration(config),
        condition_type="label_size",
    )

    expected = RalfLayoutTokenizer(config).encode_layout(
        labels=batch["layout_labels"],
        bbox=batch["layout_bbox"],
        mask=batch["layout_mask"],
    )
    condition = module._condition_kwargs(batch)

    assert torch.equal(condition["constraint_input_ids"], expected["input_ids"])
    assert torch.equal(condition["constraint_mask"], expected["attention_mask"])


def test_completion_condition_uses_full_sequence_before_decoder_shift() -> None:
    config = _small_config(max_seq_length=2, top_k=1)
    sample = _sample()
    encoded = encode_training_sample(
        sample,
        config=config,
        retrieval_indexes=[0],
        retrieval_samples=[sample],
    )
    batch = collate_training_batch([encoded])
    module = RalfTrainingModule(
        config=config,
        model=RalfForConditionalLayoutGeneration(config),
        condition_type="completion",
    )

    expected = RalfLayoutTokenizer(config).encode_layout(
        labels=batch["layout_labels"],
        bbox=batch["layout_bbox"],
        mask=batch["layout_mask"],
    )
    condition = module._condition_kwargs(batch)

    assert torch.equal(condition["constraint_input_ids"], expected["input_ids"])
    assert torch.equal(condition["constraint_mask"], expected["attention_mask"])


def test_refinement_condition_uses_cpu_noise_and_clean_teacher_forcing() -> None:
    config = _small_config(max_seq_length=2, top_k=1)
    sample = _sample()
    encoded = encode_training_sample(
        sample,
        config=config,
        retrieval_indexes=[0],
        retrieval_samples=[sample],
    )
    batch = collate_training_batch([encoded])
    module = RalfTrainingModule(
        config=config,
        model=RalfForConditionalLayoutGeneration(config),
        condition_type="refinement",
    )

    expected_bbox = batch["layout_bbox"].clone()
    torch.manual_seed(17)
    for bbox_index in range(expected_bbox.size(-1)):
        noise = torch.normal(
            0.0,
            0.01,
            size=expected_bbox[..., bbox_index].shape,
            dtype=expected_bbox.dtype,
        )
        perturbed = (expected_bbox[..., bbox_index] + noise).clamp(0.0, 1.0)
        perturbed[~batch["layout_mask"]] = 0.0
        expected_bbox[..., bbox_index] = perturbed
    expected = RalfLayoutTokenizer(config).encode_layout(
        labels=batch["layout_labels"],
        bbox=expected_bbox,
        mask=batch["layout_mask"],
    )
    clean_input_ids = batch["input_ids"].clone()
    clean_labels = batch["labels"].clone()
    clean_attention_mask = batch["attention_mask"].clone()

    torch.manual_seed(17)
    prepared_batch, condition = module._prepare_refinement_layout(batch)

    assert torch.equal(condition["constraint_input_ids"], expected["input_ids"])
    assert torch.equal(condition["constraint_mask"], expected["attention_mask"])
    assert torch.equal(prepared_batch["input_ids"], clean_input_ids)
    assert torch.equal(prepared_batch["labels"], clean_labels)
    assert torch.equal(prepared_batch["attention_mask"], clean_attention_mask)
    assert torch.equal(batch["input_ids"], clean_input_ids)
    assert torch.equal(batch["labels"], clean_labels)
    assert torch.equal(batch["attention_mask"], clean_attention_mask)


def test_refinement_training_step_passes_clean_teacher_forcing_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _small_config(max_seq_length=2, top_k=1)
    encoded = encode_training_sample(
        _sample(),
        config=config,
        retrieval_indexes=[0],
        retrieval_samples=[_sample()],
    )
    batch = collate_training_batch([encoded])
    module = RalfTrainingModule(
        config=config,
        model=RalfForConditionalLayoutGeneration(config),
        condition_type="refinement",
    )
    torch.manual_seed(17)
    clean_input_ids = batch["input_ids"].clone()
    clean_labels = batch["labels"].clone()

    captured: dict[str, torch.Tensor] = {}

    def spy_forward(model: torch.nn.Module, **kwargs: object) -> SimpleNamespace:
        del model
        captured["input_ids"] = cast(torch.Tensor, kwargs["input_ids"])
        captured["labels"] = cast(torch.Tensor, kwargs["labels"])
        return SimpleNamespace(
            loss=torch.ones(()),
            logits=torch.zeros_like(captured["input_ids"], dtype=torch.float32),
        )

    monkeypatch.setattr(module.model, "forward", MethodType(spy_forward, module.model))
    torch.manual_seed(17)
    module.training_step(batch, 0)

    assert torch.equal(captured["input_ids"], clean_input_ids)
    assert torch.equal(captured["labels"], clean_labels)
    assert torch.equal(batch["input_ids"], clean_input_ids)
    assert torch.equal(batch["labels"], clean_labels)


def test_sorted_layout_handles_annotations_and_empty_layouts() -> None:
    config = _small_config(max_seq_length=2, top_k=1)
    annotated = {
        "annotations": {"bbox": [[0.0, 0.0, 10.0, 20.0]], "category": [1]},
        "width": 100,
        "height": 200,
    }
    empty = {"annotations": {"bbox": [], "category": []}, "width": 100, "height": 200}

    sorted_layout = _sorted_layout(annotated, config)
    empty_layout = _sorted_layout(empty, config)

    assert sorted_layout["labels"].tolist() == [1, 0]
    assert sorted_layout["mask"].tolist() == [True, False]
    assert torch.allclose(
        sorted_layout["bbox"][0], torch.tensor([0.05, 0.05, 0.1, 0.1])
    )
    assert empty_layout["labels"].tolist() == [0, 0]
    assert empty_layout["mask"].tolist() == [True, False]


def test_training_dataset_and_dataloaders_load_split_and_retrieval_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _small_config(max_seq_length=2, top_k=1)
    sample = _sample()
    data_root = tmp_path / "data" / "cgl"
    data_root.mkdir(parents=True)
    (data_root / "train-000.parquet").touch()
    (data_root / "val-000.parquet").touch()
    retrieval_path = tmp_path / "train.pt"
    validation_retrieval_path = tmp_path / "validation.pt"
    torch.save({"sample-0": [0]}, retrieval_path)
    torch.save({"sample-0": [0]}, validation_retrieval_path)
    calls: list[tuple[str, str, str]] = []

    def fake_load_dataset(
        name: str, *, data_files: dict[str, list[str]], split: str
    ) -> list[dict[str, RalfSampleValue | Shaped[torch.Tensor, ...]]]:
        calls.append((name, data_files[split][0], split))
        return [sample]

    import datasets

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)
    module = RalfDataModule(
        config=config,
        data_root=str(tmp_path / "data"),
        retrieval_index_path=str(retrieval_path),
        validation_retrieval_index_path=str(validation_retrieval_path),
        batch_size=1,
    )

    module.setup("test")
    assert module.train_dataset is None
    module.setup("fit")
    assert module.train_dataset is not None
    assert module.validation_dataset is not None
    train_batch = next(iter(module.train_dataloader()))
    validation_batch = next(iter(module.val_dataloader()))

    assert train_batch["input_ids"].shape == (1, config.max_token_length)
    assert validation_batch["retrieved"].indexes is not None
    assert {item[2] for item in calls} == {"train", "val"}


def test_training_dataset_and_collator_reject_incomplete_retrieval() -> None:
    config = _small_config(max_seq_length=2, top_k=1)
    sample = _sample()
    dataset = RalfTrainingDataset(
        samples=[sample],
        config=config,
        retrieval_table={"sample-0": []},
        retrieval_samples=[sample],
    )

    assert len(dataset) == 1
    with pytest.raises(ValueError, match="no complete row"):
        _ = dataset[0]

    encoded = encode_training_sample(
        sample,
        config=config,
        retrieval_indexes=[0],
        retrieval_samples=[sample],
    )
    encoded["retrieved"].indexes = None
    with pytest.raises(ValueError, match="retrieval indexes"):
        collate_training_batch([encoded])


def test_s0_package_training_module_owns_package_model() -> None:
    config = RalfConfig(
        dataset_name="cgl",
        max_seq_length=1,
        num_bin=8,
        d_model=32,
        decoder_d_model=32,
        encoder_layers=1,
        decoder_layers=1,
        num_attention_heads=4,
        top_k=1,
    )
    model = RalfForConditionalLayoutGeneration(config)
    module = RalfTrainingModule(
        config=config,
        model=model,
        learning_rate=1e-4,
        weight_decay=1e-4,
        scheduler="none",
    )
    assert module.model is model
    assert all(
        parameter.requires_grad
        for name, parameter in module.model.named_parameters()
        if not name.startswith("layout_encoer.")
    )
    assert all(
        not parameter.requires_grad
        for name, parameter in module.model.named_parameters()
        if name.startswith("layout_encoer.")
    )


def test_training_module_runs_forward_steps_optimizer_and_scheduler() -> None:
    config = _small_config(max_seq_length=2, top_k=1)
    sample = _sample()
    encoded = encode_training_sample(
        sample,
        config=config,
        retrieval_indexes=[0],
        retrieval_samples=[sample],
    )
    batch = collate_training_batch([encoded])
    module = RalfTrainingModule(
        config=config,
        model=RalfForConditionalLayoutGeneration(config),
        learning_rate=1e-4,
        weight_decay=1e-4,
        clip_max_norm=0.05,
        epochs=30,
        scheduler="multi_step",
        scheduler_milestones=(0.7,),
    )

    forward_output = module.forward(
        input_ids=batch["input_ids"],
        labels=batch["labels"],
        attention_mask=batch["attention_mask"],
        pixel_values=batch["pixel_values"],
        saliency=batch["saliency"],
        retrieved=batch["retrieved"],
    )
    assert forward_output.logits is not None
    assert forward_output.logits.shape[:2] == batch["input_ids"].shape
    loss = module.training_step(batch, 0)
    assert loss.ndim == 0
    assert set(module.latest_step_trace) == {"train_loss", "logits"}
    validation_loss = module.validation_step(batch, 0)
    assert validation_loss.ndim == 0

    configured_value = module.configure_optimizers()
    assert isinstance(configured_value, dict)
    configured = cast(_OptimizerConfig, configured_value)
    optimizer = configured["optimizer"]
    scheduler = configured["lr_scheduler"]
    assert isinstance(optimizer, torch.optim.AdamW)
    assert isinstance(scheduler, torch.optim.lr_scheduler.MultiStepLR)
    assert set(scheduler.milestones) == {21}
    assert {group["lr"] for group in optimizer.param_groups} == {1e-5, 1e-4}

    loss.backward()
    calls: list[int] = []

    class Hook:
        def on_package_gradients_clipped(self, pl_module: RalfTrainingModule) -> None:
            assert pl_module is module
            calls.append(1)

    module._gradient_trace_hook = Hook()
    module.configure_gradient_clipping(optimizer)
    assert calls == [1]

    module.scheduler = "none"
    assert isinstance(module.configure_optimizers(), torch.optim.Optimizer)


def test_scheduler_milestone_follows_the_trainer_epoch_count() -> None:
    config = _small_config(max_seq_length=2, top_k=1)
    module = RalfTrainingModule(
        config=config,
        model=RalfForConditionalLayoutGeneration(config),
        epochs=70,
        scheduler="multi_step",
        scheduler_milestones=(0.7,),
    )

    detached = cast(_OptimizerConfig, module.configure_optimizers())["lr_scheduler"]
    assert isinstance(detached, torch.optim.lr_scheduler.MultiStepLR)
    assert set(detached.milestones) == {49}

    module.trainer = Trainer(
        max_epochs=30,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    attached = cast(_OptimizerConfig, module.configure_optimizers())["lr_scheduler"]

    assert isinstance(attached, torch.optim.lr_scheduler.MultiStepLR)
    assert set(attached.milestones) == {21}


def test_training_dataset_rejects_missing_retrieval_rows() -> None:
    with pytest.raises(ValueError, match="retrieval"):
        RalfTrainingDataset(
            samples=[],
            config=RalfConfig(max_seq_length=1, top_k=1),
            retrieval_table={},
            retrieval_samples=[],
        )


def test_sorted_layout_matches_vendor_transform_order() -> None:
    config = RalfConfig(dataset_name="cgl", max_seq_length=4)
    sample = {
        "label": [2, 3, 2],
        "center_x": [0.5, 0.5, 0.5],
        "center_y": [0.8, 0.1, 0.2],
        "width": [0.1, 0.1, 0.1],
        "height": [0.1, 0.1, 0.1],
    }

    sorted_layout = _sorted_layout(sample, config)

    assert sorted_layout["labels"].tolist() == [3, 2, 2, 0]


def test_sorted_layout_uses_vendor_source_float_order_for_ties() -> None:
    config = RalfConfig(dataset_name="cgl", max_seq_length=2)
    sample = {
        "label": [2, 2],
        "center_x": [0.4, 0.4],
        "center_y": [0.398, 0.3993333333333333],
        "width": [0.1, 0.1],
        "height": [0.028, 0.0306666666666667],
    }

    sorted_layout = _sorted_layout(sample, config)

    assert torch.equal(
        sorted_layout["bbox"],
        torch.tensor(
            [
                [0.4, 0.3993333333333333, 0.1, 0.0306666666666667],
                [0.4, 0.398, 0.1, 0.028],
            ],
            dtype=torch.float32,
        ),
    )
