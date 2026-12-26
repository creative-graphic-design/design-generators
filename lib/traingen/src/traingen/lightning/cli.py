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
            if (
                nested_key != "trainer"
                or subclass_mode
                or not isinstance(lightning_class, type)
                or not issubclass(lightning_class, Trainer)
            ):
                return super().add_lightning_class_args(
                    lightning_class, nested_key, subclass_mode, required
                )

            limit_names = tuple(
                f"limit_{phase}_batches"
                for phase in ("train", "val", "test", "predict")
            ) + ("overfit_batches",)
            trainer_parameters = signature(lightning_class).parameters
            arguments = self.add_class_arguments(
                lightning_class,
                nested_key,
                fail_untyped=False,
                instantiate=False,
                skip=set(limit_names),
                sub_configs=True,
            )
            trainer_group = self.groups[nested_key]
            trainer_doc = lightning_class.__init__.__doc__ or ""

            for name in limit_names:
                # Put int first so jsonargparse preserves counts while accepting fractions.
                trainer_group.add_argument(
                    f"--{nested_key}.{name}",
                    type=Union[int, float, None]
                    if name != "overfit_batches"
                    else Union[int, float],
                    default=trainer_parameters[name].default,
                    help=next(
                        line.strip().partition(":")[2].strip()
                        for line in trainer_doc.splitlines()
                        if line.strip().startswith(f"{name}:")
                    ),
                )

            return [*arguments, *(f"{nested_key}.{name}" for name in limit_names)]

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
