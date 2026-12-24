"""CPU checks for Flex-DM recipe initialization and checkpoint behavior."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from flex_dm.training.callbacks import FlexDmModelCheckpoint
from flex_dm.training.lightning_module import FlexDmTrainingModule


def test_training_import_does_not_change_tf32_or_environment() -> None:
    environment = os.environ.copy()
    environment.pop("NVIDIA_TF32_OVERRIDE", None)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import os
                import torch

                assert "NVIDIA_TF32_OVERRIDE" not in os.environ
                tf32_before = (
                    torch.backends.cuda.matmul.allow_tf32,
                    torch.backends.cudnn.allow_tf32,
                )

                import flex_dm.training

                assert "NVIDIA_TF32_OVERRIDE" not in os.environ
                assert tf32_before == (
                    torch.backends.cuda.matmul.allow_tf32,
                    torch.backends.cudnn.allow_tf32,
                )
                """
            ),
        ],
        check=False,
        capture_output=True,
        env=environment,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_recipe_initialization_records_seed_checkpoint_and_requires_tf32_setup(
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

    imp = FlexDmTrainingModule("tiny-config", "imp", "random")
    assert imp.model.config.masking_method == "random"
    assert imp.model.weight.item() == 0.0
    assert imp.resolved_initializer_checkpoint_path is None
    with pytest.raises(ValueError, match="initializer_checkpoint_path is required"):
        FlexDmTrainingModule("tiny-config", "exp_ft", "elem", None)

    exp_ft = FlexDmTrainingModule(
        "tiny-config",
        "exp_ft",
        "elem",
        str(checkpoint),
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
    with pytest.raises(RuntimeError, match="NVIDIA_TF32_OVERRIDE=0"):
        imp.on_fit_start()
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False
    assert os.environ["NVIDIA_TF32_OVERRIDE"] == "1"

    monkeypatch.delenv("NVIDIA_TF32_OVERRIDE")
    with pytest.raises(RuntimeError, match="NVIDIA_TF32_OVERRIDE=0"):
        imp.on_fit_start()
    assert "NVIDIA_TF32_OVERRIDE" not in os.environ

    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "0")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", True)
    imp.on_fit_start()
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False
    assert os.environ["NVIDIA_TF32_OVERRIDE"] == "0"

    metadata = tmp_path / "run"
    FlexDmModelCheckpoint().on_fit_start(
        SimpleNamespace(default_root_dir=metadata), exp_ft
    )
    run_config = json.loads((metadata / "run-config.json").read_text())
    assert run_config["resolved_initializer_checkpoint_path"] == str(
        checkpoint.resolve()
    )
    assert (
        run_config["initializer_checkpoint_sha256"]
        == exp_ft.initializer_checkpoint_sha256
    )


def test_paired_initializer_loads_strictly_and_records_resolved_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from safetensors.torch import save_file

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
    initializer = tmp_path / "model.safetensors"
    save_file({"weight": torch.tensor(7.0)}, initializer)

    paired = FlexDmTrainingModule(
        "tiny-config",
        "imp",
        "random",
        paired_replay=True,
        paired_initializer_path=str(initializer),
    )

    assert paired.model.weight.item() == 7.0
    assert paired.resolved_paired_initializer_path == initializer.resolve()
    assert (
        paired.paired_initializer_sha256
        == hashlib.sha256(initializer.read_bytes()).hexdigest()
    )
    assert paired.hparams["resolved_paired_initializer_path"] == str(
        initializer.resolve()
    )
    assert (
        paired.hparams["paired_initializer_sha256"] == paired.paired_initializer_sha256
    )

    metadata = tmp_path / "paired-run"
    FlexDmModelCheckpoint().on_fit_start(
        SimpleNamespace(default_root_dir=metadata), paired
    )
    paired_run_config = json.loads(
        (metadata / "run-config.json").read_text(encoding="utf-8")
    )
    assert paired_run_config["resolved_paired_initializer_path"] == str(
        initializer.resolve()
    )
    assert paired_run_config["paired_initializer_sha256"] == (
        paired.paired_initializer_sha256
    )

    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "0")
    paired.on_fit_start()

    invalid = tmp_path / "invalid" / "model.safetensors"
    invalid.parent.mkdir()
    save_file({"unexpected.weight": torch.tensor(7.0)}, invalid)
    with pytest.raises(RuntimeError, match=r"Unexpected key\(s\)"):
        FlexDmTrainingModule(
            "tiny-config",
            "imp",
            "random",
            paired_replay=True,
            paired_initializer_path=str(invalid),
        )

    with pytest.raises(ValueError, match="paired replay requires"):
        FlexDmTrainingModule("tiny-config", "imp", "random", paired_replay=True)
    with pytest.raises(ValueError, match="paired replay requires"):
        FlexDmTrainingModule(
            "tiny-config", "imp", "random", paired_initializer_path=str(initializer)
        )
