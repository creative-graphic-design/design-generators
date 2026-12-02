import json

import pytest
import torch
from lama import LamaConfig, LamaImageProcessor, LamaModel, convert_original_checkpoint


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
