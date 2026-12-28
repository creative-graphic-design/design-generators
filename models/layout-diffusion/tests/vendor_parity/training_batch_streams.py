"""Record the training batches that both real training commands read.

The original runs its own ``scripts/train.py`` with its own loaders and its own training
loop, and this package runs ``traingen fit`` with a shipped config. Only the work on the
model is left out: the losses, the optimizer updates and the checkpoints. None of them
draws from the CPU random state in a GPU training, and that state alone fixes the order
of the data. A recorded GPU training of the original has the same batches.
"""

from __future__ import annotations

import os
import runpy
import sys
from collections.abc import Sequence
from pathlib import Path
from unittest import mock

import torch
from layout_diffusion.training.lightning_module import LayoutDiffusionTrainingModule
from layout_diffusion_training_reference import (
    CACHE_ROOT,
    PROJECT_ROOT,
    _add_vendor_to_path,
    _install_single_rank_mpi_stub,
    _patched_vendor_tree,
)
from lightning.pytorch import LightningModule, Trainer
from traingen.lightning.steps import log_validation_loss

from training_entry_points import ORIGINAL_ARGUMENTS

STREAM_NAMES = {"rico25": "RICO_ltrb_lex", "publaynet": "PublayNet_ltrb_lex"}
ORIGINAL_DATA_ROOT = CACHE_ROOT / "original"
# The only options of the original README that are different for PubLayNet.
PUBLAYNET_OPTIONS = {
    "--lr": "5e-5",
    "--lr_anneal_steps": "400000",
    "--vocab_size": "139",
}


class _EnoughBatches(Exception):
    """Leave the original training loop, which has no option for a number of updates."""


def original_data_files(dataset_name: str) -> list[Path]:
    """Return the prepared files that the original training reads."""
    folder = (
        ORIGINAL_DATA_ROOT / "data" / "processed_datasets" / STREAM_NAMES[dataset_name]
    )
    return [folder / "src1_train.txt", folder / "src1_valid.txt"]


def original_arguments(dataset_name: str) -> list[str]:
    """Return the options of the original README, those that depend on the data last."""
    names, values = ORIGINAL_ARGUMENTS[::2], ORIGINAL_ARGUMENTS[1::2]
    shared: dict[str, str] = dict(zip(names, values, strict=True))
    own = {name: shared.pop(name) for name in PUBLAYNET_OPTIONS}
    if dataset_name == "publaynet":
        own = PUBLAYNET_OPTIONS

    return [part for option in (shared | own).items() for part in option]


def original_batches(
    dataset_name: str, *, seed: int, updates: int, output: Path
) -> torch.Tensor:
    """Run the original training script and return the token ids of every update."""
    _install_single_rank_mpi_stub()
    _add_vendor_to_path()
    from improved_diffusion import logger
    from improved_diffusion.train_util import TrainLoop

    batches: list[torch.Tensor] = []

    def forward_backward(
        self: object, batch: torch.Tensor, cond: dict[str, torch.Tensor]
    ) -> None:
        del self, batch
        batches.append(cond["input_ids"].to(torch.uint8))
        if len(batches) == updates:
            raise _EnoughBatches

    script = _patched_vendor_tree() / "scripts" / "train.py"
    command = [
        str(script),
        *original_arguments(dataset_name),
        "--checkpoint_path",
        str(output),
        "--e2e_train",
        STREAM_NAMES[dataset_name],
        "--seed",
        str(seed),
    ]
    nothing = mock.Mock(return_value=None)
    with (
        mock.patch.multiple(
            TrainLoop,
            forward_backward=forward_backward,
            forward_only=nothing,
            optimize_normal=nothing,
            log_step=nothing,
            save=nothing,
        ),
        mock.patch.multiple(logger, configure=nothing, log=nothing, dumpkvs=nothing),
        mock.patch.object(torch.nn.Module, "cuda", lambda self: self),
        # The script reads "--submit False" as true and then takes this data path.
        mock.patch.dict(os.environ, AMLT_DATA_DIR=str(ORIGINAL_DATA_ROOT)),
        mock.patch.object(sys, "argv", command),
    ):
        try:
            runpy.run_path(command[0], run_name="__main__")
        except _EnoughBatches:
            return torch.stack(batches)

    raise RuntimeError(f"the original stopped after {len(batches)} updates")


def package_batches(
    dataset_name: str,
    *,
    seed: int,
    updates: int,
    output: Path,
    arguments: Sequence[str] = (),
) -> torch.Tensor:
    """Run ``traingen fit`` and return the token ids of every update."""
    from traingen.lightning.cli import main

    batches: list[torch.Tensor] = []

    def one_parameter(module: LayoutDiffusionTrainingModule) -> torch.nn.Parameter:
        return min(module.model.parameters(), key=torch.Tensor.numel)

    def training_step(
        self: LayoutDiffusionTrainingModule,
        batch: dict[str, torch.Tensor],
        batch_idx: int,
    ) -> torch.Tensor:
        del batch_idx
        batches.append(batch["input_ids"].to(torch.uint8).cpu())
        return one_parameter(self).sum() * 0.0

    def validation_step(
        self: LayoutDiffusionTrainingModule,
        batch: dict[str, torch.Tensor],
        batch_idx: int,
    ) -> None:
        del batch, batch_idx
        log_validation_loss(self, torch.zeros(()))

    def configure_optimizers(
        self: LayoutDiffusionTrainingModule,
    ) -> torch.optim.Optimizer:
        return torch.optim.SGD([one_parameter(self)], lr=0.0)

    config = (
        PROJECT_ROOT
        / "models"
        / "layout-diffusion"
        / "configs"
        / "training"
        / f"layout_diffusion_{dataset_name}.yaml"
    )
    with (
        mock.patch.multiple(
            LayoutDiffusionTrainingModule,
            training_step=training_step,
            validation_step=validation_step,
            configure_optimizers=configure_optimizers,
            optimizer_step=LightningModule.optimizer_step,
        ),
        mock.patch.object(Trainer, "save_checkpoint"),
    ):
        main(
            [
                "fit",
                "--config",
                str(config),
                f"--seed_everything={seed}",
                "--trainer.accelerator=cpu",
                "--trainer.max_epochs=-1",
                f"--trainer.max_steps={updates}",
                "--trainer.enable_progress_bar=false",
                f"--trainer.default_root_dir={output}",
                *arguments,
            ]
        )

    return torch.stack(batches)
