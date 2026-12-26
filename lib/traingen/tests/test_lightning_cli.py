import sys
import types
from importlib.metadata import entry_points
from pathlib import Path

import torch
import pytest
from lightning.pytorch import LightningDataModule, LightningModule, Trainer
from torch.utils.data import DataLoader, TensorDataset

from traingen.lightning.cli import (
    lightning_argument_parser_class,
    lightning_cli_class,
    main,
)


class BatchCountingModel(LightningModule):
    batch_counts: list[int] = [0, 0]

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        type(self).batch_counts[0] += 1
        return self.weight * batch[0].sum()

    def validation_step(self, batch, batch_idx: int) -> None:
        type(self).batch_counts[1] += 1

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.01)


class BatchCountingDataModule(LightningDataModule):
    def _loader(self) -> DataLoader[tuple[torch.Tensor, ...]]:
        return DataLoader(
            TensorDataset(torch.arange(4, dtype=torch.float32)), batch_size=1
        )

    def train_dataloader(self) -> DataLoader[tuple[torch.Tensor, ...]]:
        return self._loader()

    def val_dataloader(self) -> DataLoader[tuple[torch.Tensor, ...]]:
        return self._loader()


@pytest.mark.parametrize("source", ["config", "command line"])
@pytest.mark.parametrize(
    ("limit", "expected_batches"),
    [
        pytest.param(1, 1, id="integer-one"),
        pytest.param(1.0, 4, id="float-one"),
        pytest.param(2, 2, id="integer-two"),
    ],
)
def test_fit_preserves_batch_limit_number_types(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    limit: int | float,
    expected_batches: int,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [sys.argv[0]])
    BatchCountingModel.batch_counts = [0, 0]
    configured_limit = limit if source == "config" else 3
    config_path = tmp_path / "fit.yaml"
    config_path.write_text(
        f"""model: {{class_path: {__name__}.BatchCountingModel}}
data: {{class_path: {__name__}.BatchCountingDataModule}}
trainer: {{max_epochs: 1, limit_train_batches: {configured_limit}, limit_val_batches: {configured_limit}, num_sanity_val_steps: 0, enable_checkpointing: false, enable_model_summary: false, accelerator: cpu, devices: 1, enable_progress_bar: false, logger: false}}
""",
        encoding="utf-8",
    )
    args = ["fit", "--config", str(config_path)]

    if source == "command line":
        args += [f"--trainer.limit_{name}_batches={limit}" for name in ("train", "val")]

    main(args)

    assert BatchCountingModel.batch_counts == [expected_batches, expected_batches]


def test_all_trainer_batch_limits_parse_integer_one_and_keep_defaults() -> None:
    parser = lightning_argument_parser_class()()
    parser.add_lightning_class_args(Trainer, "trainer")
    names = (
        "limit_train_batches",
        "limit_val_batches",
        "limit_test_batches",
        "limit_predict_batches",
        "overfit_batches",
    )

    parsed = parser.parse_args([f"--trainer.{name}=1" for name in names]).as_dict()
    assert all(type(parsed["trainer"][name]) is int for name in names)

    defaults = parser.parse_args([]).as_dict()["trainer"]
    assert [defaults[name] for name in names] == [None, None, None, None, 0.0]
    assert type(defaults["overfit_batches"]) is float
    help_text = " ".join(parser.format_help().split())
    assert "--trainer.limit_train_batches" in help_text
    for phase in ("training", "validation", "test", "prediction"):
        assert (
            f"Batches per device for {phase}: fraction as float, count as int."
            in help_text
        )


def test_lightning_cli_class_imports_lightning_lazily(monkeypatch) -> None:
    class FakeLightningCLI:
        pass

    lightning_module = types.ModuleType("lightning")
    pytorch_module = types.ModuleType("lightning.pytorch")
    cli_module = types.ModuleType("lightning.pytorch.cli")
    setattr(cli_module, "LightningCLI", FakeLightningCLI)
    setattr(pytorch_module, "cli", cli_module)
    setattr(lightning_module, "pytorch", pytorch_module)
    monkeypatch.setitem(sys.modules, "lightning", lightning_module)
    monkeypatch.setitem(sys.modules, "lightning.pytorch", pytorch_module)
    monkeypatch.setitem(sys.modules, "lightning.pytorch.cli", cli_module)

    assert lightning_cli_class() is FakeLightningCLI


def test_main_uses_yaml_class_path_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(
        "traingen.lightning.cli.lightning_argument_parser_class", lambda: dict
    )

    class FakeLightningCLI:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    lightning_module = types.ModuleType("lightning")
    pytorch_module = types.ModuleType("lightning.pytorch")
    cli_module = types.ModuleType("lightning.pytorch.cli")
    setattr(cli_module, "LightningCLI", FakeLightningCLI)
    setattr(pytorch_module, "cli", cli_module)
    setattr(lightning_module, "pytorch", pytorch_module)
    monkeypatch.setitem(sys.modules, "lightning", lightning_module)
    monkeypatch.setitem(sys.modules, "lightning.pytorch", pytorch_module)
    monkeypatch.setitem(sys.modules, "lightning.pytorch.cli", cli_module)

    with pytest.raises(SystemExit) as exit_info:
        sys.exit(main(["fit", "--config", "config.yaml"]))

    assert exit_info.value.code is None
    assert calls == [
        {
            "model_class": None,
            "datamodule_class": None,
            "parser_class": dict,
            "subclass_mode_model": True,
            "subclass_mode_data": True,
            "args": ["fit", "--config", "config.yaml"],
        }
    ]


def test_console_script_entry_point_loads_main() -> None:
    scripts = entry_points(group="console_scripts")
    traingen_script = next(script for script in scripts if script.name == "traingen")

    assert traingen_script.value == "traingen.lightning.cli:main"
    assert traingen_script.load() is main
