"""Check decoder image-patch channel ordering."""

import torch
from birefnet.modeling_birefnet import BiRefNetDecoder


def test_patch_grid_is_packed_into_channels() -> None:
    image = torch.arange(1 * 3 * 8 * 8).reshape(1, 3, 8, 8).float()
    reference = torch.zeros(1, 1, 2, 2)

    patches = BiRefNetDecoder._patches(image, reference)

    assert patches.shape == (1, 3 * 4, 4, 4)
    assert torch.equal(patches[0, :3], image[:, :, :4, :4][0])


def test_full_resolution_patch_grid_keeps_rgb_channels() -> None:
    image = torch.arange(1 * 3 * 8 * 8).reshape(1, 3, 8, 8).float()

    patches = BiRefNetDecoder._patches(image, image)

    assert patches.shape == (1, 3, 8, 8)
    assert torch.equal(patches, image)
