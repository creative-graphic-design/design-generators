"""CPU regressions for the Flex-DM Lightning input/target boundary."""

import pytest
import torch

from flex_dm.configuration_flex_dm import FlexDmColumnSpec, FlexDmConfig
from flex_dm.modeling_flex_dm import FlexDmForMaskedDocumentModeling


def _column(
    kind: str,
    width: int,
    *,
    sequence: bool = True,
    condition: dict[str, object] | None = None,
) -> FlexDmColumnSpec:
    column: FlexDmColumnSpec = {
        "type": kind,  # type: ignore[typeddict-item]
        "input_dim": width if kind == "categorical" else None,
        "shape": (width,) if kind == "numerical" else (1,),
        "is_sequence": sequence,
        "primary_label": None,
    }
    if condition is not None:
        column["loss_condition"] = condition  # type: ignore[typeddict-item]
    return column


def _training_module(monkeypatch, *, dataset: str, columns, groups, task_id: int):
    pytest.importorskip("lightning")
    pytest.importorskip("traingen")
    from flex_dm.training import lightning_module as training_module

    config = FlexDmConfig(
        dataset_name=dataset,
        input_columns=columns,
        attribute_groups=groups,
        max_seq_length=2,
        latent_dim=8,
        num_blocks=0,
        masking_method="type" if dataset == "crello" else "pos",
        l2=0,
    )
    model = FlexDmForMaskedDocumentModeling(config)

    def load_config(cls, model_config_name_or_path: str, **kwargs):
        assert model_config_name_or_path == "tiny"
        config.masking_method = kwargs["masking_method"]
        return config

    def load_model(loaded_config):
        model.config.masking_method = loaded_config.masking_method
        return model

    monkeypatch.setattr(
        training_module.FlexDmConfig,
        "from_pretrained",
        classmethod(load_config),
    )
    monkeypatch.setattr(
        training_module,
        "FlexDmForMaskedDocumentModeling",
        load_model,
    )
    monkeypatch.setattr(
        training_module,
        "sample_training_tasks",
        lambda *args, **kwargs: torch.full((1,), task_id),
    )
    return training_module.FlexDmTrainingModule("tiny", "imp", "random")


def test_loaded_training_module_stays_in_training_mode_through_validation(
    monkeypatch, tmp_path
) -> None:
    pytest.importorskip("lightning")
    pytest.importorskip("traingen")
    from lightning.pytorch import Trainer
    from torch.utils.data import DataLoader, Dataset
    from flex_dm.training.callbacks import FlexDmModelCheckpoint
    from flex_dm.training import lightning_module as training_module

    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "0")

    checkpoint = FlexDmModelCheckpoint(
        monitor="val_total_score",
        mode="max",
        save_top_k=1,
        save_last=False,
        filename="best",
        auto_insert_metric_name=False,
    )
    assert (
        checkpoint.monitor,
        checkpoint.mode,
        checkpoint.save_top_k,
        checkpoint.save_last,
    ) == (
        "val_total_score",
        "max",
        1,
        False,
    )

    columns = {
        "length": _column("categorical", 3, sequence=False),
        "type": _column("categorical", 6),
    }
    config = FlexDmConfig(
        dataset_name="crello",
        input_columns=columns,
        attribute_groups={"type": ("type",)},
        max_seq_length=2,
        latent_dim=8,
        num_blocks=0,
        masking_method="type",
        l2=0,
    )
    FlexDmForMaskedDocumentModeling(config).save_pretrained(tmp_path)
    module = training_module.FlexDmTrainingModule(str(tmp_path), "imp", "random")

    assert all(child.training for child in module.model.modules())

    monkeypatch.setattr(
        training_module,
        "sample_training_tasks",
        lambda *args, **kwargs: torch.full((1,), 2),
    )

    class TinyDataset(Dataset):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
            del index
            return {
                "length": torch.tensor([1]),
                "type": torch.tensor([[1], [2]]),
            }

    batches = DataLoader(TinyDataset(), batch_size=1)
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        limit_train_batches=2,
        limit_val_batches=2,
        num_sanity_val_steps=0,
        logger=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        default_root_dir=tmp_path / "seed-17",
        callbacks=[checkpoint],
    )
    trainer.fit(module, train_dataloaders=batches, val_dataloaders=batches)

    assert all(child.training for child in module.model.modules())
    checkpoint_dir = tmp_path / "seed-17" / "checkpoints"
    assert (checkpoint_dir / "best.ckpt").is_file()
    assert (checkpoint_dir / "final.ckpt").is_file()
    assert (tmp_path / "seed-17" / "run-config.json").is_file()
    assert not any(path.name.startswith("last") for path in checkpoint_dir.iterdir())


def test_crello_condition_uses_original_type_labels_not_mask_tokens(
    monkeypatch,
) -> None:
    """Masked and unused type tokens are model inputs, never loss conditions."""
    columns = {
        "length": _column("categorical", 3, sequence=False),
        "type": _column("categorical", 6),
        "color": _column(
            "numerical",
            2,
            condition={"key": "type", "mask": (True, True, True, True, True, True)},
        ),
    }
    module = _training_module(
        monkeypatch,
        dataset="crello",
        columns=columns,
        groups={"type": ("type",)},
        task_id=2,
    )
    batch = {
        "length": torch.tensor([[0]]),
        "type": torch.tensor([[[1], [2]]]),
        "color": torch.tensor([[[1.0, 2.0], [3.0, 4.0]]]),
    }

    inputs, labels, masks, task_ids = module.prepare_batch(batch)
    condition_loss = module.model._compute_loss(
        {"color": torch.zeros((1, 2, 2))},
        labels,
        {"color": masks["color"]},
        task_ids,
    )
    output = module.model(inputs=inputs, labels=labels, masks=masks, task_ids=task_ids)

    assert condition_loss["color"].isfinite()
    assert output.loss is not None
    assert torch.equal(labels["type"], batch["type"])
    assert inputs["type"].squeeze(-1).tolist() == [[6, 7]]
    assert "task" not in labels
    assert "task" in inputs


def test_rico_sort_keeps_auxiliary_task_out_of_targets(monkeypatch) -> None:
    """The auxiliary task label belongs to model inputs, not RICO targets."""
    columns = {
        "length": _column("categorical", 3, sequence=False),
        **{
            key: _column("categorical", 16 if key == "type" else 64)
            for key in ("type", "left", "top", "width", "height", "icon")
        },
    }
    module = _training_module(
        monkeypatch,
        dataset="rico",
        columns=columns,
        groups={
            "type": ("type",),
            "pos": ("left", "top", "width", "height"),
            "attr": ("icon",),
        },
        task_id=3,
    )
    batch = {
        "length": torch.tensor([[1]]),
        **{
            key: torch.tensor([[[1], [2]]])
            for key in ("type", "left", "top", "width", "height", "icon")
        },
    }

    inputs, labels, masks, task_ids = module.prepare_batch(batch)
    output = module.model(inputs=inputs, labels=labels, masks=masks, task_ids=task_ids)

    assert output.loss is not None
    assert "task" not in labels
    assert "task" in inputs
