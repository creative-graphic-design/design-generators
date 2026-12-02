"""Check the pinned BiRefNet checkpoint matrix."""

from birefnet.birefnet_checkpoints import CHECKPOINTS


def test_checkpoint_matrix_has_all_pinned_repositories() -> None:
    assert len(CHECKPOINTS) == 16
    assert len({checkpoint.revision for checkpoint in CHECKPOINTS.values()}) == 16
    assert all(len(checkpoint.revision) == 40 for checkpoint in CHECKPOINTS.values())


def test_checkpoint_matrix_covers_thirteen_large_and_three_tiny_backbones() -> None:
    backbones = [checkpoint.backbone for checkpoint in CHECKPOINTS.values()]
    assert backbones.count("swin_large_patch4_window12_384") == 13
    assert backbones.count("swin_tiny_patch4_window7_224") == 3
