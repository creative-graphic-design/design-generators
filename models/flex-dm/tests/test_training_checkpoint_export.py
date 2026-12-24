"""Tests for exporting Lightning training checkpoints for evaluation."""

import sys
from collections.abc import Sequence
from pathlib import Path

import pytest
import torch

from flex_dm.configuration_flex_dm import FlexDmConfig
from flex_dm.modeling_flex_dm import FlexDmForMaskedDocumentModeling


def test_export_training_checkpoint_preserves_model_and_resolved_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("lightning")
    pytest.importorskip("traingen")
    from lightning.pytorch import Trainer
    from torch.utils.data import DataLoader, Dataset

    from flex_dm.training.callbacks import FlexDmModelCheckpoint
    from flex_dm.training import checkpoint_export
    from flex_dm.training.lightning_module import FlexDmTrainingModule

    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "0")
    config = FlexDmConfig(
        dataset_name="crello",
        input_columns={
            "length": {
                "type": "categorical",
                "input_dim": 3,
                "shape": (1,),
                "is_sequence": False,
                "primary_label": None,
            },
            "type": {
                "type": "categorical",
                "input_dim": 3,
                "shape": (1,),
                "is_sequence": True,
                "primary_label": 0,
            },
        },
        attribute_groups={"type": ("type",)},
        max_seq_length=2,
        latent_dim=8,
        num_blocks=0,
        masking_method="type",
        l2=0,
    )
    config_dir = tmp_path / "config"
    FlexDmForMaskedDocumentModeling(config).save_pretrained(config_dir)
    module = FlexDmTrainingModule(str(config_dir), "imp", "type")

    class TinyDataset(Dataset):
        def __len__(self) -> int:
            return 1

        def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
            del index
            return {
                "length": torch.tensor([1]),
                "type": torch.tensor([[1], [2]]),
            }

    def select_type_task(
        task_names: Sequence[str],
        masking_method: str,
        *,
        batch_size: int,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        del task_names, masking_method, generator
        return torch.full((batch_size,), 2, dtype=torch.long)

    monkeypatch.setattr(
        "flex_dm.training.lightning_module.sample_training_tasks", select_type_task
    )
    batches = DataLoader(TinyDataset(), batch_size=1)
    checkpoint_callback = FlexDmModelCheckpoint(
        monitor="val_total_score",
        mode="max",
        save_top_k=1,
        save_last=False,
        filename="best",
        auto_insert_metric_name=False,
    )
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        num_sanity_val_steps=0,
        logger=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        default_root_dir=tmp_path / "training",
        callbacks=[checkpoint_callback],
    )
    trainer.fit(module, train_dataloaders=batches, val_dataloaders=batches)
    checkpoint_path = tmp_path / "training" / "checkpoints" / "best.ckpt"
    assert checkpoint_path.is_file()

    output_dir = tmp_path / "exported"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "flex-dm-export-training-checkpoint",
            "--checkpoint",
            str(checkpoint_path),
            "--model-config",
            str(config_dir),
            "--output-dir",
            str(output_dir),
        ],
    )
    checkpoint_export.main()
    exported = FlexDmForMaskedDocumentModeling.from_pretrained(output_dir)

    exported_config = exported.config.to_dict()
    training_config = module.model.config.to_dict()
    exported_config.pop("_name_or_path")
    training_config.pop("_name_or_path")
    assert exported_config == training_config
    original_state = module.model.state_dict()
    exported_state = exported.state_dict()
    assert original_state.keys() == exported_state.keys()
    assert all(
        torch.equal(original_state[key], exported_state[key]) for key in original_state
    )
