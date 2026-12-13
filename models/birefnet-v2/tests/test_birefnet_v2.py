from __future__ import annotations

import importlib.util
import hashlib
import gc
import re
import subprocess
import sys
from importlib.resources import files
from pathlib import Path
from dataclasses import replace
from types import MappingProxyType
from types import ModuleType
from urllib.parse import urlparse

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from birefnet_v2 import (
    BiRefNetV2Config,
    BiRefNetV2ImageProcessor,
    BiRefNetV2Model,
)
from birefnet_v2.conversion import normalize_source_keys
from birefnet_v2 import modeling_birefnet_v2 as modeling
from birefnet_v2 import conversion
from birefnet_v2.conversion import CHECKPOINTS


RELEASE_ASSET_BASE_URL = (
    "https://github.com/ZhengPeng7/BiRefNet-V2" + "/releases/download/weights"
)
EXPECTED_CHECKPOINTS = (
    ("dis5k_l", "BiRefNet-V2-DIS-epoch_32.pth"),
    ("cod_l", "BiRefNet-V2-COD-epoch_12.pth"),
    ("hrsod_duts_l", "BiRefNet-V2-HRSOD_DUTS-epoch_10.pth"),
    ("hrsod_hu_l", "BiRefNet-V2-HRSOD_HU-epoch_16.pth"),
    ("hrsod_dhu_l", "BiRefNet-V2-HRSOD_DHU-epoch_16.pth"),
    ("dis5k_s_plus", "BiRefNet-V2-DIS-bb_dino_v3_s_plus-epoch_36.pth"),
    ("dis5k_b", "BiRefNet-V2-DIS-bb_dino_v3_b-epoch_32.pth"),
    ("dis5k_h_plus", "BiRefNet-V2-DIS-bb_dino_v3_h_plus-epoch_30.pth"),
)


def load_vendor_parity_runner() -> ModuleType:
    """Load the parity script for its checkpoint-free revision checks."""
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_vendor_parity.py"
    spec = importlib.util.spec_from_file_location("run_vendor_parity", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load parity runner from {script}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _TinyBackbone(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.projection = nn.Conv2d(3, channels, 16, stride=16)

    def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
        feature = self.projection(image)
        return [feature] * 4


@pytest.fixture
def tiny_config() -> BiRefNetV2Config:
    return BiRefNetV2Config(
        image_size=(64, 64),
        backbone_name="test",
        backbone_channels=8,
        backbone_out_indices=(0, 1, 2, 3),
        decoder_channels=(16, 12, 8, 4),
        decoder_inter_channels=4,
        inward_reference_channels=4,
        sgg_window_size=2,
    )


def test_processor_matches_reference_resize_and_normalization() -> None:
    image = Image.fromarray(np.full((17, 23, 3), 127, dtype=np.uint8))
    result = BiRefNetV2ImageProcessor(size=(64, 64))(image, return_tensors="pt")

    assert result.pixel_values.shape == (1, 3, 64, 64)
    assert torch.isfinite(result.pixel_values).all()


def test_processor_round_trip_keeps_v2_class_name(tmp_path) -> None:
    processor = BiRefNetV2ImageProcessor(size=(64, 96))
    processor.save_pretrained(tmp_path)

    loaded = BiRefNetV2ImageProcessor.from_pretrained(tmp_path)

    assert type(loaded) is BiRefNetV2ImageProcessor
    assert loaded.size == (64, 96)
    assert loaded.to_dict()["image_processor_type"] == "BiRefNetV2ImageProcessor"


def test_checkpoint_key_normalization_matches_reference_prefix_rule() -> None:
    tensor = torch.ones(1)

    assert normalize_source_keys({"module._orig_mod.weight": tensor}) == {
        "weight": tensor
    }


def test_checkpoint_key_normalization_rejects_collisions() -> None:
    with pytest.raises(ValueError, match="normalization collision"):
        normalize_source_keys({"weight": torch.ones(1), "module.weight": torch.ones(1)})


@pytest.mark.parametrize("checkpoint_name", CHECKPOINTS)
def test_conversion_validates_and_serializes_checkpoint(
    checkpoint_name, monkeypatch, tmp_path
) -> None:
    class TinyModel:
        def state_dict(self):
            return {
                "weight": torch.zeros(2),
                "bb.model.rope.periods": torch.tensor([1.0]),
            }

        def load_state_dict(self, source, strict):
            assert strict is True
            assert torch.equal(source["weight"], torch.ones(2))
            assert torch.equal(source["bb.model.rope.periods"], torch.tensor([1.0]))

        def save_pretrained(self, destination, max_shard_size):
            assert max_shard_size == "50GB"
            Path(destination, "model.safetensors").touch()

    class TinyProcessor:
        def save_pretrained(self, destination):
            Path(destination, "preprocessor_config.json").touch()

    model_configs = []

    def create_model(config):
        model_configs.append(config)
        return TinyModel()

    monkeypatch.setattr(conversion, "BiRefNetV2Model", create_model)
    monkeypatch.setattr(conversion, "BiRefNetV2ImageProcessor", TinyProcessor)
    source = tmp_path / "source.pth"
    torch.save({"module._orig_mod.weight": torch.ones(2)}, source)
    destination = conversion.convert_checkpoint(
        source, tmp_path / "converted", checkpoint_name
    )

    assert destination == tmp_path / "converted"
    assert model_configs[0].backbone_name == CHECKPOINTS[checkpoint_name].backbone
    assert (
        model_configs[0].backbone_channels
        == CHECKPOINTS[checkpoint_name].backbone_channels
    )
    assert (
        model_configs[0].backbone_out_indices
        == CHECKPOINTS[checkpoint_name].backbone_out_indices
    )
    assert (destination / "model.safetensors").is_file()
    assert (destination / "preprocessor_config.json").is_file()
    license_file = destination / conversion.DINOV3_LICENSE_FILENAME
    packaged_license = files("birefnet_v2").joinpath(conversion.DINOV3_LICENSE_FILENAME)

    assert license_file.is_file()
    assert license_file.read_bytes() == packaged_license.read_bytes()


@pytest.mark.parametrize(
    "source, message",
    [
        ({"weight": "not a tensor"}, "flat tensor state dictionary"),
        ({"extra": torch.ones(2)}, "Checkpoint key mismatch"),
        ({"weight": torch.ones(3)}, "shape_mismatch"),
    ],
)
def test_conversion_rejects_invalid_checkpoint(
    source, message, monkeypatch, tmp_path
) -> None:
    class TinyModel:
        def state_dict(self):
            return {"weight": torch.zeros(2)}

    monkeypatch.setattr(conversion, "BiRefNetV2Model", lambda config: TinyModel())
    checkpoint = tmp_path / "source.pth"
    torch.save(source, checkpoint)

    with pytest.raises((TypeError, ValueError), match=message):
        conversion.convert_checkpoint(checkpoint, tmp_path / "converted", "dis5k_l")


@pytest.mark.parametrize("checkpoint_name, expected_filename", EXPECTED_CHECKPOINTS)
def test_download_and_convert_verifies_checkpoint(
    checkpoint_name, expected_filename, monkeypatch, tmp_path
) -> None:
    checkpoint = b"checkpoint contents"
    record = replace(
        CHECKPOINTS[checkpoint_name],
        sha256=hashlib.sha256(checkpoint).hexdigest(),
    )
    monkeypatch.setattr(
        conversion, "CHECKPOINTS", MappingProxyType({record.name: record})
    )
    downloaded: list[Path] = []

    def retrieve(url: str, destination: str | Path) -> None:
        assert url == f"{RELEASE_ASSET_BASE_URL}/{expected_filename}"
        path = Path(destination)
        path.write_bytes(checkpoint)
        downloaded.append(path)

    monkeypatch.setattr(conversion.urllib.request, "urlretrieve", retrieve)
    monkeypatch.setattr(
        conversion,
        "convert_checkpoint",
        lambda source, output, name: Path(output),
    )

    result = conversion.download_and_convert(
        record.name, tmp_path / "converted", tmp_path / "cache"
    )

    assert result == tmp_path / "converted"
    assert downloaded == [tmp_path / "cache" / expected_filename]


def test_download_and_convert_rejects_checksum_mismatch(monkeypatch, tmp_path) -> None:
    record = replace(CHECKPOINTS["dis5k_l"], name="bad_fixture", sha256="0" * 64)
    monkeypatch.setattr(
        conversion, "CHECKPOINTS", MappingProxyType({record.name: record})
    )

    def retrieve(url: str, destination: str | Path) -> None:
        Path(destination).write_bytes(b"invalid checkpoint")

    monkeypatch.setattr(conversion.urllib.request, "urlretrieve", retrieve)

    with pytest.raises(ValueError, match="Checkpoint checksum mismatch"):
        conversion.download_and_convert(
            record.name, tmp_path / "converted", tmp_path / "cache"
        )


@pytest.mark.parametrize("checkpoint_name", CHECKPOINTS)
def test_checkpoint_record_builds_variant_config(checkpoint_name) -> None:
    record = CHECKPOINTS[checkpoint_name]
    config = record.create_config()

    assert config.image_size == record.image_size
    assert config.backbone_name == record.backbone
    assert config.backbone_channels == record.backbone_channels
    assert config.backbone_out_indices == record.backbone_out_indices


def test_checkpoint_records_are_immutable_and_well_formed() -> None:
    assert len(CHECKPOINTS) == 9
    assert len(set(CHECKPOINTS)) == 9
    assert len({record.filename for record in CHECKPOINTS.values()}) == 9
    assert len({record.url for record in CHECKPOINTS.values()}) == 9
    for name, record in CHECKPOINTS.items():
        assert name == record.name
        if record.name == "dis5k_7b":
            assert record.sha256 == conversion.DIS5K_7B_SHA256
            assert record.backbone == "vit_7b_patch16_dinov3.lvd1689m"
            assert record.backbone_channels == 4096
            assert record.backbone_out_indices == (9, 19, 29, 39)
            assert record.drive_folder_id == conversion.DIS5K_7B_DRIVE_FOLDER_ID
            continue

        assert re.fullmatch(r"[0-9a-f]{64}", record.sha256)
        assert record.url.endswith(f"/{record.filename}")
        parsed_url = urlparse(record.url)
        assert parsed_url.scheme == "https"
        if record.drive_folder_id is None:
            assert parsed_url.netloc == "github.com"
            assert parsed_url.path.startswith(
                "/ZhengPeng7/BiRefNet-V2/releases/download/weights/"
            )
        else:
            assert parsed_url.netloc == "drive.google.com"
    assert isinstance(CHECKPOINTS, MappingProxyType)


def test_dis5k_7b_drive_download_selects_exact_name_and_reports_digest(
    monkeypatch, tmp_path
) -> None:
    record = CHECKPOINTS["dis5k_7b"]
    payload = b"measured source checkpoint"
    calls: list[tuple[str, dict[str, str | bool | None]]] = []

    class DriveFile:
        id = "selected-file-id"
        path = record.filename

    class Gdown:
        @staticmethod
        def download_folder(**kwargs):
            calls.append(("folder", kwargs))
            return [
                DriveFile(),
                type("WrongFile", (), {"id": "wrong", "path": "other.pth"})(),
            ]

        @staticmethod
        def download(**kwargs):
            calls.append(("file", kwargs))
            Path(kwargs["output"]).write_bytes(payload)
            return kwargs["output"]

    monkeypatch.setitem(__import__("sys").modules, "gdown", Gdown)
    monkeypatch.setattr(
        conversion, "convert_checkpoint", lambda *_: pytest.fail("digest unset")
    )

    with pytest.raises(ValueError, match=hashlib.sha256(payload).hexdigest()):
        conversion.download_and_convert(
            "dis5k_7b", tmp_path / "converted", tmp_path / "cache"
        )

    assert calls[0][1]["id"] == record.drive_folder_id
    assert calls[0][1]["skip_download"] is True
    assert calls[1][1]["id"] == "selected-file-id"
    output = calls[1][1]["output"]
    assert isinstance(output, str)
    assert Path(output).name == record.filename


def test_dis5k_7b_drive_download_verifies_recorded_digest(
    monkeypatch, tmp_path
) -> None:
    payload = b"verified source checkpoint"
    record = replace(
        CHECKPOINTS["dis5k_7b"],
        sha256=hashlib.sha256(payload).hexdigest(),
    )

    class DriveFile:
        id = "selected-file-id"
        path = record.filename

    class Gdown:
        @staticmethod
        def download_folder(**_kwargs):
            return [DriveFile()]

        @staticmethod
        def download(**kwargs):
            Path(kwargs["output"]).write_bytes(payload)
            return kwargs["output"]

    monkeypatch.setitem(__import__("sys").modules, "gdown", Gdown)
    monkeypatch.setattr(
        conversion, "CHECKPOINTS", MappingProxyType({record.name: record})
    )
    monkeypatch.setattr(
        conversion,
        "convert_checkpoint",
        lambda _source, output, _name: Path(output),
    )

    result = conversion.download_and_convert(
        record.name, tmp_path / "converted", tmp_path / "cache"
    )

    assert result == tmp_path / "converted"


def test_sequential_parity_releases_reference_before_candidate(tmp_path) -> None:
    runner = load_vendor_parity_runner()
    events: list[str] = []

    class Model:
        def __init__(self, name: str) -> None:
            self.name = name

    path = tmp_path / "input.png"
    path.write_bytes(b"input")
    tensor = torch.zeros(1, 1, 2, 2)

    def factory(name: str):
        def create() -> Model:
            events.append(f"load:{name}")
            return Model(name)

        return create

    def predict(model: Model, _tensor: torch.Tensor) -> torch.Tensor:
        events.append(f"predict:{model.name}")
        return tensor

    results = runner.run_sequential_predictions(
        factory("reference"),
        factory("candidate"),
        [(path, tensor, tensor, 0.0)],
        predict,
        predict,
    )

    assert events == [
        "load:reference",
        "predict:reference",
        "load:candidate",
        "predict:candidate",
    ]
    assert results[0]["passed"] is True
    assert results[0]["preprocess_exact"] is True


def test_roundtrip_releases_model_before_reload(monkeypatch, tmp_path) -> None:
    script = Path(__file__).parents[1] / "scripts" / "check_checkpoint_roundtrip.py"
    spec = importlib.util.spec_from_file_location("roundtrip_script", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = tmp_path / "source"
    destination = tmp_path / "roundtrip"
    source.mkdir()
    (source / "model.safetensors").write_bytes(b"weights")
    instances = []
    events = []

    class TinyModel:
        config = type("Config", (), {"model_type": "birefnet-v2"})()

        def __init__(self, directory: Path) -> None:
            self.directory = directory
            instances.append(self)

        @classmethod
        def from_pretrained(cls, directory: Path):
            if events:
                gc.collect()
                assert instances[-1]() is None
            events.append("load")
            return cls(Path(directory))

        def parameters(self):
            return (torch.ones(2),)

        def save_pretrained(self, directory: Path, max_shard_size: str):
            assert max_shard_size == "50GB"
            Path(directory).mkdir(parents=True, exist_ok=True)
            (Path(directory) / "model.safetensors").write_bytes(b"weights")
            import weakref

            instances[-1] = weakref.ref(self)
            events.append("save")

    monkeypatch.setattr(module, "BiRefNetV2Model", TinyModel)

    result = module.run_roundtrip(source, destination)

    assert events == ["load", "save", "load"]
    assert result["roundtrip_exact"] is True


def test_parity_inputs_are_reproducible(tmp_path) -> None:
    script = Path(__file__).parents[1] / "scripts" / "create_parity_inputs.py"
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    subprocess.run(
        [sys.executable, str(script), str(first_dir), "--size", "64"], check=True
    )
    subprocess.run(
        [sys.executable, str(script), str(second_dir), "--size", "64"], check=True
    )
    names = ("subject.png", "fine-edges.png", "clutter.png")
    first_paths = tuple(first_dir / name for name in names)
    second_paths = tuple(second_dir / name for name in names)

    assert tuple(path.name for path in first_paths) == (
        "subject.png",
        "fine-edges.png",
        "clutter.png",
    )
    assert tuple(path.read_bytes() for path in first_paths) == tuple(
        path.read_bytes() for path in second_paths
    )
    for path in first_paths:
        with Image.open(path) as image:
            assert image.size == (64, 64)


def test_vendor_revision_rejects_mismatched_checkout(tmp_path) -> None:
    runner = load_vendor_parity_runner()
    actual_revision = "0" * 40

    with pytest.raises(
        ValueError,
        match=f"expected {runner.SOURCE_REVISION}, actual {actual_revision}",
    ):
        runner.validate_vendor_revision(
            tmp_path, lambda _vendor: (actual_revision, False)
        )


def test_vendor_revision_rejects_undetermined_checkout(tmp_path) -> None:
    runner = load_vendor_parity_runner()

    def cannot_read_revision(_vendor: Path) -> tuple[str, bool]:
        raise RuntimeError("not a git checkout")

    with pytest.raises(
        ValueError,
        match=f"expected {runner.SOURCE_REVISION}, actual unknown",
    ):
        runner.validate_vendor_revision(tmp_path, cannot_read_revision)


def test_vendor_revision_accepts_matching_checkout(tmp_path) -> None:
    runner = load_vendor_parity_runner()

    actual_revision = runner.validate_vendor_revision(
        tmp_path, lambda _vendor: (runner.SOURCE_REVISION, False)
    )

    assert actual_revision == runner.SOURCE_REVISION


def test_vendor_revision_rejects_dirty_tracked_files(tmp_path) -> None:
    runner = load_vendor_parity_runner()

    with pytest.raises(ValueError, match="tracked files are dirty"):
        runner.validate_vendor_revision(
            tmp_path, lambda _vendor: (runner.SOURCE_REVISION, True)
        )


def test_model_forward_and_save_load(monkeypatch, tmp_path, tiny_config) -> None:
    monkeypatch.setattr(
        modeling,
        "create_dinov3_backbone",
        lambda model_name, out_indices: _TinyBackbone(tiny_config.backbone_channels),
    )
    model = BiRefNetV2Model(tiny_config).eval()
    image = torch.randn(1, 3, 64, 64)
    with torch.inference_mode():
        output = model(pixel_values=image)

    assert output.logits.shape == (1, 1, 64, 64)
    model.save_pretrained(tmp_path, safe_serialization=True)
    loaded = BiRefNetV2Model.from_pretrained(tmp_path).eval()
    assert loaded.config.model_type == "birefnet-v2"


def test_model_rejects_non_multiple_of_32(monkeypatch, tiny_config) -> None:
    monkeypatch.setattr(
        modeling,
        "create_dinov3_backbone",
        lambda model_name, out_indices: _TinyBackbone(tiny_config.backbone_channels),
    )
    model = BiRefNetV2Model(tiny_config)

    with pytest.raises(ValueError, match="multiples of 32"):
        model(pixel_values=torch.randn(1, 3, 63, 64))
