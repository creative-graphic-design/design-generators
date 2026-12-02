"""Check canonical Swin checkpoint-key conversion."""

import torch
from laygen.nn.swin_transformer import convert_swin_state_dict


def test_canonical_swin_keys_map_to_timm_stage_layout() -> None:
    state = {
        "layers.0.downsample.reduction.weight": torch.zeros(1),
        "layers.2.blocks.1.attn.qkv.weight": torch.zeros(1),
        "norm3.weight": torch.zeros(1),
    }

    mapped = convert_swin_state_dict(state)

    assert set(mapped) == {
        "layers.1.downsample.reduction.weight",
        "layers.2.blocks.1.attn.qkv.weight",
        "norm.weight",
    }


def test_prefix_filter_keeps_only_package_backbone_keys() -> None:
    state = {
        "bb.patch_embed.proj.weight": torch.zeros(1),
        "decoder.conv.weight": torch.zeros(1),
    }

    mapped = convert_swin_state_dict(state, prefix="bb.")

    assert set(mapped) == {"patch_embed.proj.weight"}
