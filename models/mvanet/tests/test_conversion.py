"""Tests for MVANet checkpoint conversion and its report."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from mvanet import conversion


class FakeModel:
    """Minimal model surface used to exercise conversion bookkeeping."""

    def __init__(self, missing: tuple[str, ...] = (), unexpected: tuple[str, ...] = ()):
        self.missing = missing
        self.unexpected = unexpected
        self.loaded: dict[str, torch.Tensor] = {}

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {
            "mvanet.weight": torch.zeros(1),
            "mvanet.backbone.model.patch": torch.zeros(1),
        }

    def load_state_dict(
        self, state: dict[str, torch.Tensor], *, strict: bool
    ) -> tuple[list[str], list[str]]:
        assert strict is False
        self.loaded = state
        return list(self.missing), list(self.unexpected)

    def eval(self) -> FakeModel:
        return self

    def save_pretrained(self, output_dir: Path, *, safe_serialization: bool) -> None:
        assert safe_serialization is True
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "model.safetensors").touch()


class FakeImageProcessor:
    """Minimal processor serialization surface used by conversion."""

    def save_pretrained(self, output_dir: Path) -> None:
        (output_dir / "preprocessor_config.json").touch()


def patch_converter(
    monkeypatch: pytest.MonkeyPatch,
    model: FakeModel,
) -> None:
    monkeypatch.setattr(conversion, "MVANetModel", lambda config: model)
    monkeypatch.setattr(conversion, "MVANetConfig", lambda: object())
    monkeypatch.setattr(conversion, "MVANetImageProcessor", FakeImageProcessor)
    monkeypatch.setattr(conversion, "convert_swin_state_dict", lambda state: state)


def test_convert_checkpoint_maps_keys_and_writes_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = FakeModel()
    patch_converter(monkeypatch, model)
    checkpoint = tmp_path / "source.pth"
    torch.save(
        {
            "module.weight": torch.ones(1),
            "module.backbone.patch": torch.ones(1),
            "module.loss.weight": torch.ones(1),
            "module.backbone.relative_position_index": torch.ones(1),
        },
        checkpoint,
    )
    output_dir = tmp_path / "converted"

    report = conversion.convert_checkpoint(checkpoint, output_dir)

    assert set(model.loaded) == {
        "mvanet.weight",
        "mvanet.backbone.model.patch",
    }
    assert report["ignored_training_keys"] == ["mvanet.loss.weight"]
    assert report["missing_keys"] == []
    assert report["unexpected_keys"] == []
    assert report["checkpoint_sha256"] == conversion.sha256_file(checkpoint)
    assert json.loads((output_dir / "conversion_report.json").read_text()) == report
    assert (output_dir / "model.safetensors").is_file()
    assert (output_dir / "preprocessor_config.json").is_file()


def test_convert_checkpoint_rejects_non_mapping_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_converter(monkeypatch, FakeModel())
    checkpoint = tmp_path / "source.pth"
    torch.save([torch.ones(1)], checkpoint)

    with pytest.raises(TypeError, match="state dictionary"):
        conversion.convert_checkpoint(checkpoint, tmp_path / "converted")


def test_convert_checkpoint_rejects_unmapped_backbone_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_converter(monkeypatch, FakeModel())
    checkpoint = tmp_path / "source.pth"
    torch.save({"backbone.unmapped": torch.ones(1)}, checkpoint)

    with pytest.raises(RuntimeError, match="Unmapped Swin checkpoint keys"):
        conversion.convert_checkpoint(checkpoint, tmp_path / "converted")


def test_convert_checkpoint_reports_missing_and_unexpected_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_converter(monkeypatch, FakeModel(missing=("missing",), unexpected=("extra",)))
    checkpoint = tmp_path / "source.pth"
    torch.save({"weight": torch.ones(1)}, checkpoint)

    with pytest.raises(RuntimeError) as error:
        conversion.convert_checkpoint(checkpoint, tmp_path / "converted")

    assert json.loads(str(error.value)) == {
        "checkpoint_name": "source.pth",
        "checkpoint_sha256": conversion.sha256_file(checkpoint),
        "ignored_training_keys": [],
        "missing_keys": ["missing"],
        "source_key_count": 1,
        "unexpected_keys": ["extra"],
    }
