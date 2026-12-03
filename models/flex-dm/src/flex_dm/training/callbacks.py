"""Flex-DM checkpoint selection and final-artifact handling."""

from __future__ import annotations

import json
from pathlib import Path

from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint


class FlexDmCheckpoint(ModelCheckpoint):
    """Keep the best validation score and a separate final checkpoint."""

    def __init__(self) -> None:
        """Select one checkpoint by validation score."""
        super().__init__(
            monitor="val_total_score",
            mode="max",
            save_top_k=1,
            save_last=False,
            filename="best",
            auto_insert_metric_name=False,
        )

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        """Place checkpoint artifacts under the configured run directory."""
        if self.dirpath is None:
            self.dirpath = str(Path(trainer.default_root_dir) / "checkpoints")

        super().setup(trainer, pl_module, stage)

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Record resolved recipe settings beside the checkpoints."""
        run_dir = Path(trainer.default_root_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "run-config.json").write_text(
            json.dumps(dict(pl_module.hparams), indent=2) + "\n", encoding="utf-8"
        )

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Save the final state separately from the best checkpoint."""
        if not trainer.is_global_zero:
            return

        final_path = Path(trainer.default_root_dir) / "checkpoints" / "final.ckpt"
        final_path.parent.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(str(final_path))
