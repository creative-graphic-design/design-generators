from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from birefnet import conversion
from birefnet.configuration_birefnet import BiRefNetConfig
from birefnet.image_processing_birefnet import BiRefNetImageProcessor
from birefnet.model_card import write_birefnet_model_card
from PIL import Image


def test_config_round_trips_non_default_geometry() -> None:
    config = BiRefNetConfig(
        backbone="swin_tiny_patch4_window7_224",
        image_size=(32, 48),
        architecture_name="BiRefNet_lite",
    )

    restored = BiRefNetConfig.from_dict(config.to_dict())

    assert restored.backbone == "swin_tiny_patch4_window7_224"
    assert tuple(restored.image_size) == (32, 48)
    assert restored.architecture_name == "BiRefNet_lite"


def test_processor_resizes_rgb_images_and_restores_original_sizes() -> None:
    processor = BiRefNetImageProcessor(size=(4, 6))
    grayscale = Image.fromarray(np.full((2, 3), 128, dtype=np.uint8))
    rgba = np.full((3, 2, 4), 255, dtype=np.uint8)

    batch = processor([grayscale, rgba])
    masks = processor.post_process_masks(
        torch.zeros(2, 1, 4, 6), original_sizes=[(2, 3), (3, 2)]
    )

    assert batch.pixel_values.shape == (2, 3, 4, 6)
    assert batch.pixel_values.dtype == torch.float32
    assert len(masks) == 2
    assert masks[0].shape == (1, 2, 3)
    assert masks[1].shape == (1, 3, 2)
    assert torch.allclose(masks[0], torch.full_like(masks[0], 0.5))


def test_processor_uses_reference_opencv_linear_resize() -> None:
    processor = BiRefNetImageProcessor(size=(3, 5))
    image = np.arange(4 * 7 * 3, dtype=np.uint8).reshape(4, 7, 3)

    actual = processor(image).pixel_values[0]
    resized = cv2.resize(image, (5, 3), interpolation=cv2.INTER_LINEAR)
    expected = torch.from_numpy(resized.astype(np.float32) / 255).permute(2, 0, 1)
    expected = (
        expected - torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    ) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]

    assert torch.equal(actual, expected)


def test_processor_accepts_single_numpy_image_and_checks_size_count() -> None:
    processor = BiRefNetImageProcessor(size=2)
    image = np.zeros((3, 4, 3), dtype=np.uint8)

    batch = processor(image)

    assert batch.pixel_values.shape == (1, 3, 2, 2)
    with pytest.raises(ValueError):
        processor.post_process_masks(torch.zeros(2, 1, 2, 2), [(2, 2)])


def test_convert_checkpoint_downloads_pinned_source_and_rejects_unknown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    downloaded: list[tuple[str, str, str, bool]] = []
    converted: list[tuple[str, str | Path, str | Path]] = []

    def fake_download(**kwargs: str | bool) -> str:
        downloaded.append(
            (
                str(kwargs["repo_id"]),
                str(kwargs["filename"]),
                str(kwargs["revision"]),
                bool(kwargs["token"]),
            )
        )
        return "/tmp/pinned.safetensors"

    def fake_convert(name: str, source: str | Path, output: str | Path) -> Path:
        converted.append((name, source, output))
        return Path(output)

    monkeypatch.setattr(conversion, "hf_hub_download", fake_download)
    monkeypatch.setattr(conversion, "convert_checkpoint_file", fake_convert)

    result = conversion.convert_checkpoint("BiRefNet", tmp_path)

    assert result == tmp_path
    assert downloaded[0][:2] == ("ZhengPeng7/BiRefNet", "model.safetensors")
    assert downloaded[0][3] is False
    assert converted == [("BiRefNet", "/tmp/pinned.safetensors", tmp_path)]
    with pytest.raises(ValueError, match="Unknown BiRefNet checkpoint"):
        conversion.convert_checkpoint("unknown", tmp_path)


def test_convert_local_checkpoint_saves_all_components(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = {
        "bb.layers.0.blocks.0.weight": torch.ones(1),
        "head.weight": torch.zeros(1),
    }
    loaded: dict[str, torch.Tensor] = {}

    class FakeModel:
        def __init__(self, _config: BiRefNetConfig) -> None:
            pass

        def load_state_dict(
            self, state: dict[str, torch.Tensor], *, strict: bool
        ) -> tuple[list[str], list[str]]:
            assert not strict
            loaded.update(state)
            return (["ignored.relative_position_index"], [])

        def save_pretrained(self, directory: Path, *, safe_serialization: bool) -> None:
            assert safe_serialization
            (directory / "model.safetensors").write_bytes(b"weights")

    class FakeProcessor:
        def __init__(self, *, size: tuple[int, int]) -> None:
            assert size == (1024, 1024)

        def save_pretrained(self, directory: Path) -> None:
            (directory / "preprocessor_config.json").write_text("{}")

    monkeypatch.setattr(conversion, "load_file", lambda *_args, **_kwargs: source)
    monkeypatch.setattr(
        conversion,
        "convert_swin_state_dict",
        lambda state: {"layers.1.blocks.0.weight": state["layers.0.blocks.0.weight"]},
    )
    monkeypatch.setattr(conversion, "BiRefNetModel", FakeModel)
    monkeypatch.setattr(conversion, "BiRefNetImageProcessor", FakeProcessor)
    monkeypatch.setattr(conversion, "write_birefnet_model_card", lambda *_args: None)

    destination = conversion.convert_checkpoint_file(
        "BiRefNet", "/tmp/source.safetensors", tmp_path / "checkpoint"
    )

    assert destination == tmp_path / "checkpoint"
    assert loaded["backbone.model.layers.1.blocks.0.weight"].equal(torch.ones(1))
    assert loaded["head.weight"].equal(torch.zeros(1))
    assert sorted(path.name for path in destination.iterdir()) == [
        "model.safetensors",
        "preprocessor_config.json",
    ]


def test_convert_local_checkpoint_reports_key_mismatches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class MismatchedModel:
        def __init__(self, _config: BiRefNetConfig) -> None:
            pass

        def load_state_dict(
            self, _state: dict[str, torch.Tensor], *, strict: bool
        ) -> tuple[list[str], list[str]]:
            assert not strict
            return (["missing.weight"], ["unexpected.weight"])

    monkeypatch.setattr(conversion, "load_file", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(conversion, "BiRefNetModel", MismatchedModel)

    with pytest.raises(ValueError, match="Checkpoint key mismatch"):
        conversion.convert_checkpoint_file("BiRefNet", "source.safetensors", tmp_path)

    with pytest.raises(ValueError, match="Unknown BiRefNet checkpoint"):
        conversion.convert_checkpoint_file("unknown", "source.safetensors", tmp_path)


def test_load_converted_model_uses_local_only_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    loaded: list[tuple[Path, bool]] = []

    class FakeModel:
        @classmethod
        def from_pretrained(cls, path: Path, *, local_files_only: bool) -> str:
            loaded.append((path, local_files_only))
            return "model"

    monkeypatch.setattr(conversion, "BiRefNetModel", FakeModel)

    assert conversion.load_converted_model(tmp_path) == "model"
    assert loaded == [(tmp_path, True)]


def test_model_card_writer_creates_checkpoint_readme(tmp_path: Path) -> None:
    path = write_birefnet_model_card(tmp_path, "BiRefNet_HR")

    assert path == tmp_path / "README.md"
    assert "checkpoints/BiRefNet_HR" in path.read_text()


def test_model_card_uses_checkpoint_license_declaration() -> None:
    from birefnet.model_card import build_birefnet_model_card

    declared = build_birefnet_model_card("BiRefNet_HR")
    unspecified = build_birefnet_model_card("BiRefNet-DIS5K-TR_TEs")

    assert declared.data.to_dict()["license"] == "mit"
    assert unspecified.data.to_dict()["license"] == "other"
    assert "does not specify a license" in unspecified.content
