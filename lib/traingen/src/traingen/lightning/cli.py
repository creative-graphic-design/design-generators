"""Shared LightningCLI entry point for train-ourselves packages."""

from __future__ import annotations

from collections.abc import Callable
from inspect import signature
from typing import TYPE_CHECKING, Union

if TYPE_CHECKING:
    from lightning.pytorch import (
        Callback,
        LightningDataModule,
        LightningModule,
        Trainer,
    )
    from lightning.pytorch.cli import LightningArgumentParser, LightningCLI


def lightning_cli_class() -> type[LightningCLI]:
    """Return LightningCLI without importing Lightning at package import time."""
    from lightning.pytorch.cli import LightningCLI

    return LightningCLI


def lightning_argument_parser_class() -> type[LightningArgumentParser]:
    """Return a parser that preserves integer and float trainer batch limits."""
    from lightning.pytorch import Trainer
    from lightning.pytorch.cli import LightningArgumentParser

    class TraingenLightningArgumentParser(LightningArgumentParser):
        def add_lightning_class_args(
            self,
            lightning_class: Union[
                Callable[
                    ..., Union[Trainer, LightningModule, LightningDataModule, Callback]
                ],
                type[Trainer],
                type[LightningModule],
                type[LightningDataModule],
                type[Callback],
            ],
            nested_key: str,
            subclass_mode: bool = False,
            required: bool = True,
        ) -> list[str]:
            if lightning_class is not Trainer:
                return super().add_lightning_class_args(
                    lightning_class, nested_key, subclass_mode, required
                )

            phases = (
                ("limit_train_batches", "training"),
                ("limit_val_batches", "validation"),
                ("limit_test_batches", "test"),
                ("limit_predict_batches", "prediction"),
            )
            limit_names = tuple(name for name, _ in phases)
            trainer_parameters = signature(lightning_class).parameters
            arguments = self.add_class_arguments(
                lightning_class,
                nested_key,
                fail_untyped=False,
                instantiate=False,
                skip=set(limit_names),
                sub_configs=True,
            )
            trainer_groups = self.groups
            if trainer_groups is None:
                raise RuntimeError("Lightning argument groups are unavailable.")

            trainer_group = trainer_groups[nested_key]
            for name, phase in phases:
                trainer_group.add_argument(
                    f"--{nested_key}.{name}",
                    type=Union[int, float, None],
                    default=trainer_parameters[name].default,
                    help=f"Batches per device for {phase}: fraction as float, count as int.",
                )

            return [
                *arguments,
                *(f"{nested_key}.{name}" for name in limit_names),
            ]

    return TraingenLightningArgumentParser


def main(args: list[str] | None = None) -> None:
    """Run a model-agnostic LightningCLI from YAML ``class_path`` entries.

    Args:
        args: Optional CLI arguments for tests. When omitted, LightningCLI reads
            ``sys.argv``.

    Raises:
        SystemExit: If LightningCLI argument parsing fails.
    """
    lightning_cli_class()(
        model_class=None,
        datamodule_class=None,
        parser_class=lightning_argument_parser_class(),
        subclass_mode_model=True,
        subclass_mode_data=True,
        args=args,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
