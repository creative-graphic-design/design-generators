import numpy as np
import pytest
from lama import LamaImageProcessor
from lama.image_processing_lama import _rgb_array
from PIL import Image


def test_processor_normalizes_rgb_binarizes_mask_and_symmetric_pads():
    image = np.zeros((9, 17, 3), dtype=np.uint8)
    image[0, 0] = (255, 128, 0)
    low_intensity_image = np.ones((9, 17, 3), dtype=np.uint8)
    mask = np.zeros((9, 17), dtype=np.uint8)
    mask[2, 3] = 1

    batch = LamaImageProcessor().preprocess([image, low_intensity_image], [mask, mask])

    assert tuple(batch["pixel_values"].shape) == (2, 3, 16, 24)
    assert tuple(batch["mask"].shape) == (2, 1, 16, 24)
    assert batch["pixel_values"][0, 1, 0, 0].item() == float(np.float32(128 / 255))
    assert batch["pixel_values"][1, 0, 0, 0].item() == float(np.float32(1 / 255))
    assert batch["mask"].sum().item() == 4
    assert batch["pixel_values"][0, 0, 9, 0].item() == 0
    assert batch["image_sizes"].tolist() == [[9, 17], [9, 17]]
    assert _rgb_array(np.ones((8, 8, 3), dtype=np.float32)).max() == 1


def test_processor_accepts_pil_and_batches():
    image = Image.new("RGB", (8, 8), (10, 20, 30))
    mask = Image.new("L", (8, 8), 128)
    batch = LamaImageProcessor().preprocess([image, image], [mask, mask])
    assert batch["mask"].sum().item() == 128


def test_processor_rejects_unsupported_shapes_and_batch_sizes():
    processor = LamaImageProcessor()
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    mask = np.zeros((8, 8), dtype=np.uint8)

    with pytest.raises(ValueError, match="batch sizes"):
        processor.preprocess([image], [mask, mask])
    with pytest.raises(ValueError, match="dimensions"):
        processor.preprocess(image, np.zeros((7, 8), dtype=np.uint8))
    with pytest.raises(ValueError, match="three RGB"):
        processor.preprocess(np.zeros((8, 8), dtype=np.uint8), mask)
    with pytest.raises(ValueError, match="return_tensors"):
        processor.preprocess(image, mask, return_tensors="np")


def test_processor_handles_float_ranges_and_single_channel_masks():
    image = np.full((8, 8, 3), 127.5, dtype=np.float32)
    mask = np.zeros((8, 8, 1), dtype=np.uint8)
    mask[0, 0, 0] = 1

    batch = LamaImageProcessor().preprocess(image, mask)

    assert batch["pixel_values"][0, 0, 0, 0].item() == float(np.float32(0.5))
    assert batch["mask"][0, 0, 0, 0].item() == 1


def test_processor_rejects_invalid_modulo_and_mismatched_padded_shapes():
    with pytest.raises(ValueError, match="modulo"):
        LamaImageProcessor(modulo=0)

    images = [np.zeros((8, 8, 3), dtype=np.uint8), np.zeros((9, 8, 3), dtype=np.uint8)]
    masks = [np.zeros((8, 8), dtype=np.uint8), np.zeros((9, 8), dtype=np.uint8)]
    with pytest.raises(ValueError, match="padded dimensions"):
        LamaImageProcessor().preprocess(images, masks)
