import numpy as np
import torch
from lama import LamaConfig, LamaImageProcessor, LamaModel, LamaPipeline
from PIL import Image


def test_pipeline_round_trip_and_preserves_unmasked_pixels(tmp_path):
    model = LamaModel(LamaConfig(ngf=8, n_downsampling=1, n_blocks=0))
    pipeline = LamaPipeline(model, LamaImageProcessor())
    pipeline.save_pretrained(tmp_path)
    loaded = LamaPipeline.from_pretrained(tmp_path, local_files_only=True)
    assert loaded.to("cpu") is loaded
    image = Image.fromarray(np.full((9, 13, 3), 127, dtype=np.uint8))
    mask = Image.fromarray(np.zeros((9, 13), dtype=np.uint8))

    result = loaded(image, mask)

    assert result.images is not None
    assert tuple(result.images.shape) == (3, 9, 13)
    torch.testing.assert_close(result.images, torch.full((3, 9, 13), 127 / 255))


def test_pipeline_sets_eval_and_fills_masked_pixels_from_model_prediction():
    model = LamaModel(LamaConfig(ngf=8, n_downsampling=1, n_blocks=0))
    assert model.training
    pipeline = LamaPipeline(model, LamaImageProcessor())
    assert not model.training
    image = Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8))
    mask = Image.fromarray(np.full((8, 8), 255, dtype=np.uint8))
    batch = pipeline.image_processor.preprocess(image, mask)

    with torch.inference_mode():
        prediction = model(
            torch.cat(
                (
                    batch["pixel_values"] * (1 - batch["mask"]),
                    batch["mask"],
                ),
                dim=1,
            )
        ).predicted_image

    result = pipeline(image, mask)

    assert result.images is not None
    assert prediction is not None
    torch.testing.assert_close(result.images, prediction[0])
