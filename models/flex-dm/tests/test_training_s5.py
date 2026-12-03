"""CPU checks for Flex-DM recipe initialization and checkpoint behavior."""

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from flex_dm.training.callbacks import FlexDmCheckpoint
from flex_dm.training.lightning_module import FlexDmTrainingModule, _total_score


def test_recipe_initialization_records_seed_checkpoint_and_disables_tf32(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from flex_dm.training import lightning_module

    class TinyModel(nn.Module):
        def __init__(self, config) -> None:
            super().__init__()
            self.config = config
            self.weight = nn.Parameter(torch.tensor(0.0))

    monkeypatch.setattr(
        lightning_module,
        "FlexDmConfig",
        SimpleNamespace(
            from_pretrained=lambda path, **kwargs: SimpleNamespace(**kwargs)
        ),
    )
    monkeypatch.setattr(lightning_module, "FlexDmForMaskedDocumentModeling", TinyModel)
    checkpoint = tmp_path / "seed-0-best.ckpt"
    torch.save({"state_dict": {"model.weight": torch.tensor(7.0)}}, checkpoint)

    imp = FlexDmTrainingModule("tiny-config", "ours-imp", "random")
    assert imp.model.config.masking_method == "random"
    assert imp.model.weight.item() == 0.0
    assert imp.resolved_initializer_checkpoint_path is None
    with pytest.raises(ValueError, match="initializer_checkpoint_path is required"):
        FlexDmTrainingModule("tiny-config", "ours-exp-ft", "elem", None)

    monkeypatch.setenv("FLEX_DM_INITIALIZER_CHECKPOINT_PATH", str(checkpoint))
    exp_ft = FlexDmTrainingModule(
        "tiny-config",
        "ours-exp-ft",
        "elem",
        "${FLEX_DM_INITIALIZER_CHECKPOINT_PATH}",
    )
    assert exp_ft.model.config.masking_method == "elem"
    assert exp_ft.model.weight.item() == 7.0
    assert exp_ft.resolved_initializer_checkpoint_path == checkpoint.resolve()
    assert (
        exp_ft.initializer_checkpoint_sha256
        == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    )

    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "1")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", True)
    imp.on_fit_start()
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False
    assert os.environ["NVIDIA_TF32_OVERRIDE"] == "0"

    metadata = tmp_path / "run"
    FlexDmCheckpoint().on_fit_start(SimpleNamespace(default_root_dir=metadata), exp_ft)
    run_config = json.loads((metadata / "run-config.json").read_text())
    assert run_config["resolved_initializer_checkpoint_path"] == str(
        checkpoint.resolve()
    )
    assert (
        run_config["initializer_checkpoint_sha256"]
        == exp_ft.initializer_checkpoint_sha256
    )


def test_original_total_score_averages_masked_column_scores() -> None:
    config = SimpleNamespace(
        dataset_name="crello",
        task_names=("random",),
        input_columns={
            "length": {"is_sequence": False},
            "type": {"is_sequence": True, "type": "categorical"},
            "left": {"is_sequence": True, "type": "numerical"},
        },
    )
    labels = {
        "length": torch.tensor([[1]]),
        "type": torch.tensor([[[1], [2]]]),
        "left": torch.tensor([[[1.0, 0.0], [1.0, 0.0]]]),
    }
    logits = {
        "type": torch.tensor([[[[0.0, 2.0, 0.0]], [[0.0, 0.0, 2.0]]]]),
        "left": torch.tensor([[[0.0, 1.0], [0.0, 1.0]]]),
    }
    masks = {"type": torch.tensor([[True, True]]), "left": torch.tensor([[True, True]])}

    score = _total_score(config, logits, labels, masks, torch.tensor([0]))

    torch.testing.assert_close(score, torch.tensor(0.5))
