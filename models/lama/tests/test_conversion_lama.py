import hashlib
import json
import zipfile

import pytest
import torch
from lama import LamaConfig, LamaImageProcessor, LamaModel, convert_original_checkpoint
from lama.conversion import convert_original_checkpoint_archive, file_sha256


def test_conversion_saves_standard_weights_and_processor(tmp_path):
    checkpoint = tmp_path / "best.ckpt"
    output_dir = tmp_path / "converted"
    model = LamaModel(LamaConfig(ngf=8, n_downsampling=1, n_blocks=1))
    state = {f"module.{key}": value for key, value in model.state_dict().items()}
    torch.save({"state_dict": state}, checkpoint)

    report = convert_original_checkpoint(
        checkpoint=checkpoint,
        output_dir=output_dir,
        config=LamaConfig(ngf=8, n_downsampling=1, n_blocks=1),
    )

    assert report["missing_keys"] == []
    assert report["unexpected_keys"] == []
    assert json.loads((output_dir / "conversion_report.json").read_text())[
        "checkpoint_sha256"
    ]
    assert LamaModel.from_pretrained(output_dir, local_files_only=True).config.ngf == 8
    assert isinstance(
        LamaImageProcessor.from_pretrained(output_dir), LamaImageProcessor
    )


def test_conversion_rejects_unexpected_generator_keys(tmp_path):
    checkpoint = tmp_path / "best.ckpt"
    model = LamaModel(LamaConfig(ngf=8, n_downsampling=1, n_blocks=0))
    state = dict(model.state_dict())
    state["generator.unexpected"] = torch.zeros(1)
    torch.save({"state_dict": state}, checkpoint)

    with pytest.raises(RuntimeError, match="unexpected_keys"):
        convert_original_checkpoint(
            checkpoint=checkpoint,
            output_dir=tmp_path / "converted",
            config=LamaConfig(ngf=8, n_downsampling=1, n_blocks=0),
        )


def test_conversion_reads_checkpoint_from_source_archive(tmp_path):
    source_checkpoint = tmp_path / "best.ckpt"
    model = LamaModel(LamaConfig(ngf=8, n_downsampling=1, n_blocks=0))
    torch.save({"state_dict": model.state_dict()}, source_checkpoint)
    config = b"model: small\n"
    source_archive = tmp_path / "big-lama.zip"
    with zipfile.ZipFile(source_archive, "w") as archive:
        archive.write(source_checkpoint, "big-lama/models/best.ckpt")
        archive.writestr("big-lama/config.yaml", config)

    report = convert_original_checkpoint_archive(
        source_archive=source_archive,
        output_dir=tmp_path / "converted",
        config=LamaConfig(ngf=8, n_downsampling=1, n_blocks=0),
        expected_checkpoint_sha256=file_sha256(source_checkpoint),
        expected_config_sha256=hashlib.sha256(config).hexdigest(),
    )

    assert report["missing_keys"] == []
    assert report["unexpected_keys"] == []


def test_small_model_runs_fourier_residual_blocks():
    model = LamaModel(
        LamaConfig(ngf=8, n_downsampling=1, n_blocks=1, global_ratio=0.75)
    ).eval()
    pixels = torch.rand(1, 4, 16, 16)

    with torch.inference_mode():
        prediction = model(pixels).predicted_image

    assert prediction is not None
    assert tuple(prediction.shape) == (1, 3, 16, 16)
    assert bool(torch.all((prediction >= 0) & (prediction <= 1)))
