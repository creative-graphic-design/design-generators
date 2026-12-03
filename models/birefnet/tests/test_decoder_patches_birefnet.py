import torch
from birefnet.modeling_birefnet import BiRefNetDecoder


def test_decoder_blocks_accept_lateral_sum_and_patch_features() -> None:
    decoder = BiRefNetDecoder((3072, 1536, 768, 384))

    blocks = decoder.decoder_block3, decoder.decoder_block2, decoder.decoder_block1
    channels = tuple(block.conv_in.in_channels for block in blocks) + (
        decoder.conv_out1[0].in_channels,
    )
    assert channels == (1920, 960, 480, 240)
    branches = decoder.ipt_blk3, decoder.ipt_blk2, decoder.ipt_blk1
    assert tuple(branch.conv_out.out_channels for branch in branches) == (192, 96, 48)


def test_patch_grid_is_packed_into_channels() -> None:
    image = torch.arange(1 * 3 * 8 * 8).reshape(1, 3, 8, 8).float()
    reference = torch.zeros(1, 1, 2, 2)

    patches = BiRefNetDecoder._patches(image, reference)

    expected = image.reshape(1, 3, 4, 2, 4, 2).permute(0, 1, 2, 4, 3, 5)
    assert torch.equal(patches, expected.reshape(1, 3 * 16, 2, 2))


def test_full_resolution_patch_grid_keeps_rgb_channels() -> None:
    image = torch.arange(1 * 3 * 8 * 8).reshape(1, 3, 8, 8).float()

    patches = BiRefNetDecoder._patches(image, image)

    assert torch.equal(patches, image)
