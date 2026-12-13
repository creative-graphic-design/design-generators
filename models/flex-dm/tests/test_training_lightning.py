"""Flex-DM Lightning adapter tests."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn


def test_datamodule_creates_splits_and_lazy_loaders(monkeypatch, tmp_path) -> None:
    pytest.importorskip("lightning")
    from flex_dm.training import datamodule as datamodule_module

    class TinyDataset:
        def __init__(self, data_dir, dataset_name, split, sample_order=None) -> None:
            self.split = split
            self.sample_order = sample_order

        def __len__(self) -> int:
            return len(self.sample_order) if self.sample_order is not None else 2

        def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
            value = index if self.sample_order is None else self.sample_order[index]
            return {"value": torch.tensor(value)}

        def collate_fn(self, records) -> dict[str, torch.Tensor]:
            return {"value": torch.stack([record["value"] for record in records])}

    monkeypatch.setattr(datamodule_module, "FlexDmTfrecordDataset", TinyDataset)
    data = datamodule_module.FlexDmDataModule(
        data_dir=str(tmp_path / "data" / "crello"),
        dataset_name="crello",
        batch_size=2,
        shuffle_train=False,
    )
    data.setup()
    assert data.data_dir == tmp_path / "data" / "crello"
    assert set(data.datasets) == {"train", "val", "test"}
    assert next(iter(data.train_dataloader()))["value"].tolist() == [0, 1]
    assert next(iter(data.val_dataloader()))["value"].tolist() == [0, 1]
    assert next(iter(data.test_dataloader()))["value"].tolist() == [0, 1]

    fit_data = datamodule_module.FlexDmDataModule(
        data_dir=str(tmp_path), dataset_name="crello", shuffle_train=False
    )
    fit_data.setup("fit")
    assert set(fit_data.datasets) == {"train", "val"}

    test_data = datamodule_module.FlexDmDataModule(
        data_dir=str(tmp_path), dataset_name="crello", shuffle_train=False
    )
    test_data.setup("test")
    assert set(test_data.datasets) == {"test"}

    for loader_name in ("train_dataloader", "val_dataloader", "test_dataloader"):
        lazy_data = datamodule_module.FlexDmDataModule(
            data_dir=str(tmp_path), dataset_name="crello", shuffle_train=False
        )
        assert next(iter(getattr(lazy_data, loader_name)()))["value"].numel() == 2

    requests = []

    def batch_requests(phase, epoch):
        requests.append((phase, epoch))
        return iter(
            [
                SimpleNamespace(
                    phase=phase,
                    epoch=3,
                    batch_index=0,
                    indices=(0,),
                    tasks=torch.tensor([epoch]),
                    masks={},
                    deltas={},
                )
            ]
        )

    cursor = SimpleNamespace(batch_requests=batch_requests)
    monkeypatch.setattr(datamodule_module, "PairedReplayCursor", lambda *_: cursor)
    paired_data = datamodule_module.FlexDmDataModule(
        data_dir=str(tmp_path),
        dataset_name="crello",
        paired_replay=True,
        paired_replay_tape_path=str(tmp_path / "tape.jsonl.gz"),
    )
    paired_data.setup("fit")
    paired_data.trainer = SimpleNamespace(current_epoch=2, sanity_checking=False)
    assert [batch["value"].tolist() for batch in paired_data.val_dataloader()] == [[0]]
    assert [batch["value"].tolist() for batch in paired_data.train_dataloader()] == [
        [0]
    ]
    assert requests == [("validation", 3), ("train", 3)]


def test_datamodule_replays_recorded_train_and_validation_orders(
    monkeypatch, tmp_path
) -> None:
    pytest.importorskip("lightning")
    from flex_dm.training import datamodule as datamodule_module

    class TinyDataset:
        def __init__(self, data_dir, dataset_name, split, sample_order=None) -> None:
            del data_dir, dataset_name
            self.split = split
            self.order = sample_order

        def __len__(self) -> int:
            return len(self.order) if self.order is not None else 2

        def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
            values = (index, index + 1) if self.order is None else self.order
            return {"value": torch.tensor(values[index])}

        def collate_fn(self, records) -> dict[str, torch.Tensor]:
            return {"value": torch.stack([record["value"] for record in records])}

    monkeypatch.setattr(datamodule_module, "FlexDmTfrecordDataset", TinyDataset)
    train_order = tmp_path / "train.txt"
    val_order = tmp_path / "val.txt"
    train_order.write_text("1\n0\n1\n", encoding="utf-8")
    val_order.write_text("1\n0\n", encoding="utf-8")
    data = datamodule_module.FlexDmDataModule(
        data_dir=str(tmp_path),
        dataset_name="crello",
        batch_size=3,
        train_order_path=str(train_order),
        val_order_path=str(val_order),
    )
    data.setup("fit")

    assert next(iter(data.train_dataloader()))["value"].tolist() == [1, 0, 1]
    assert next(iter(data.val_dataloader()))["value"].tolist() == [1, 0]


def test_lightning_module_prepares_batches_logs_losses_and_configures_optimizer(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    pytest.importorskip("lightning")
    pytest.importorskip("traingen")
    from flex_dm.training import lightning_module as training_module
    from flex_dm.training import masking as masking_module
    from safetensors.torch import save_file
    from traingen.optim import KerasAdam

    columns = {
        "length": {
            "type": "categorical",
            "input_dim": 4,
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
        "left": {
            "type": "numerical",
            "input_dim": None,
            "shape": (1,),
            "is_sequence": True,
            "primary_label": None,
        },
    }

    class TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(2.0))
            self.seen_inputs = None
            self.config = SimpleNamespace(
                dataset_name="crello",
                task_names=("elem",),
                masking_method="elem",
                input_columns=columns,
                attribute_groups={"type": ("type",)},
                input_dtype="set",
            )

        def forward(self, *, inputs, labels, masks, task_ids):
            self.seen_inputs = inputs
            del masks, task_ids
            loss = self.weight.square()
            return SimpleNamespace(
                loss=loss,
                loss_components={"type": loss},
                l2_loss=loss * 0,
                logits={
                    "type": torch.nn.functional.one_hot(
                        labels["type"].long(), num_classes=3
                    ).float(),
                    "left": inputs["left"],
                },
            )

    def load_config(cls, model_config_name_or_path: str, **kwargs):
        assert model_config_name_or_path == "tiny"
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr(
        training_module.FlexDmConfig, "from_pretrained", classmethod(load_config)
    )
    monkeypatch.setattr(
        training_module,
        "FlexDmForMaskedDocumentModeling",
        lambda config: TinyModel(),
    )
    module = training_module.FlexDmTrainingModule("tiny", "imp", "elem")
    initializer = tmp_path / "model.safetensors"
    save_file({"weight": torch.tensor(2.0)}, initializer)
    paired = training_module.FlexDmTrainingModule(
        "tiny",
        "imp",
        "elem",
        paired_replay=True,
        paired_initializer_path=str(initializer),
    )
    logged: list[str] = []
    log_options: dict[str, dict[str, bool | int]] = {}

    def record_log(name: str, value: torch.Tensor, **kwargs: bool | int) -> None:
        del value
        logged.append(name)
        log_options[name] = kwargs

    monkeypatch.setattr(module, "log", record_log)

    batch = {
        "length": torch.tensor([[1], [1]]),
        "type": torch.tensor([[[1], [2]], [[2], [1]]]),
        "left": torch.tensor([[[0.1], [0.2]], [[0.3], [0.4]]]),
    }
    paired_batch = {
        **batch,
        "length": torch.tensor([[0], [2]]),
        "_paired_replay_task_ids": torch.tensor([0, 0]),
        "_paired_replay_identity": torch.tensor([0, 1, 0]),
        "_paired_replay_mask_type": torch.tensor([[True, False], [False, True]]),
        "_paired_replay_mask_left": torch.tensor([[True, False], [False, True]]),
        "_paired_replay_mask_length": torch.ones(2, 1, dtype=torch.bool),
        "_paired_replay_actions_type": torch.tensor([1, 2], dtype=torch.uint8),
        "_paired_replay_random_type": torch.tensor([[7]], dtype=torch.long),
        "_paired_replay_actions_left": torch.tensor([1, 2], dtype=torch.uint8),
        "_paired_replay_random_left": torch.tensor([[0.25]], dtype=torch.float32),
    }

    def unexpected_draw(*args, **kwargs):
        raise AssertionError("paired replay must not draw masking randomness")

    paired.log = lambda *args, **kwargs: None
    acknowledgements = []
    paired._paired_replay_cursor = lambda: SimpleNamespace(
        acknowledge_batch=lambda *identity: acknowledgements.append(identity)
    )
    with monkeypatch.context() as no_draws:
        no_draws.setattr(training_module, "sample_training_tasks", unexpected_draw)
        no_draws.setattr(training_module, "prepare_training_batch", unexpected_draw)
        for name in ("multinomial", "rand", "randint", "randn"):
            no_draws.setattr(masking_module, name, unexpected_draw)

        modified, targets, masks, tasks = paired.prepare_batch(paired_batch)
        assert tasks.tolist() == [0, 0]
        assert modified["task"].tolist() == [[0], [0]]
        torch.testing.assert_close(targets["type"], paired_batch["type"])
        assert modified["type"].squeeze(-1).tolist() == [[3, 4], [2, 7]]
        torch.testing.assert_close(
            modified["left"].squeeze(-1),
            torch.tensor([[10.0, 0.0], [0.3, 0.25]]),
        )
        assert masks["type"].tolist() == [[True, False], [False, True]]
        assert paired.training_step(paired_batch, 0).item() == 4.0
        paired_batch["_paired_replay_identity"] = torch.tensor([1, 1, 0])
        assert paired.validation_step(paired_batch, 0).item() == 4.0

    assert acknowledgements == [("train", 1, 0), ("validation", 1, 0)]

    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "0")
    module.on_fit_start()

    loss = module.training_step(batch, 0)
    assert loss.item() == 4.0
    assert module.latest_step_trace["task_ids"].tolist() == [0, 0]
    assert module.latest_step_trace["train_loss"].requires_grad is False
    assert logged == ["type", "l2", "train_loss"]

    logged.clear()
    assert module.validation_step(batch, 0).item() == 4.0
    assert logged == ["val_loss", "val_total_score"]
    assert log_options["val_total_score"] == {
        "on_step": False,
        "on_epoch": True,
        "batch_size": 1,
    }

    optimizer = module.configure_optimizers()
    assert isinstance(optimizer, KerasAdam)
    assert optimizer.param_groups[0]["lr"] == 1e-4
    assert optimizer.param_groups[0]["betas"] == (0.9, 0.999)
    assert optimizer.param_groups[0]["eps"] == 1e-7
    module.model.weight.grad = torch.tensor(3.0)
    module.configure_gradient_clipping(optimizer, gradient_clip_val=0.0)
    torch.testing.assert_close(module.model.weight.grad, torch.tensor(1.0))
    with pytest.raises(ValueError, match="per-parameter clip_norm"):
        module.configure_gradient_clipping(optimizer, gradient_clip_val=1.0)

    monkeypatch.setattr(
        module.model,
        "forward",
        lambda **kwargs: SimpleNamespace(loss=None, loss_components=None, l2_loss=None),
    )
    with pytest.raises(RuntimeError, match="requires task losses"):
        module.training_step(batch, 0)
    with pytest.raises(RuntimeError, match="requires a loss"):
        module.validation_step(batch, 0)
