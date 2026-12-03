"""Flex-DM model tests."""

import torch

from flex_dm import FlexDmForMaskedDocumentModeling

from flex_dm.testing import tiny_config


def _inputs(config):
    return {
        key: torch.zeros(
            (1, 2, int(column["shape"][-1])),
            dtype=torch.float32 if column["type"] == "numerical" else torch.long,
        )
        for key, column in config.input_columns.items()
    } | {"length": torch.tensor([[1]])}


def test_forward_shapes_and_no_layout_generation_method() -> None:
    """Model forward returns per-head outputs without layout-level APIs."""
    config = tiny_config()
    model = FlexDmForMaskedDocumentModeling(config)
    output = model(inputs=_inputs(config), output_hidden_states=True)

    assert output.logits["left"].shape == (1, 2, 1, 64)
    assert output.logits["image_embedding"].shape == (1, 2, 4)
    assert output.hidden_states.shape == (1, 2, 16)
    assert not hasattr(model, "generate_layout")


def test_save_pretrained_roundtrip(tmp_path) -> None:
    """Loading a saved model preserves its parameters and outputs."""
    torch.manual_seed(2026)
    config = tiny_config()
    model = FlexDmForMaskedDocumentModeling(config)
    model.eval()
    inputs = _inputs(config)
    with torch.no_grad():
        expected_logits = model(inputs=inputs).logits

    model.save_pretrained(tmp_path)

    loaded = FlexDmForMaskedDocumentModeling.from_pretrained(tmp_path)
    loaded.eval()
    with torch.no_grad():
        actual_logits = loaded(inputs=inputs).logits

    assert loaded.config.model_type == "flex-dm"
    assert all(
        torch.equal(value, loaded.state_dict()[key])
        for key, value in model.state_dict().items()
    )
    # Exact parameters may still differ by float32 CPU accumulation roundoff.
    for key, value in expected_logits.items():
        torch.testing.assert_close(actual_logits[key], value, rtol=0, atol=1e-6)


def test_forward_tuple_and_loss() -> None:
    """Forward supports tuple output and reconstruction loss."""
    config = tiny_config()
    model = FlexDmForMaskedDocumentModeling(config)
    inputs = _inputs(config)
    labels = {key: value.clone() for key, value in inputs.items()}
    masks = {
        key: torch.ones(value.shape[:2], dtype=torch.bool)
        for key, value in labels.items()
        if config.input_columns[key]["is_sequence"]
    }

    output = model(inputs=inputs, labels=labels, masks=masks, return_dict=False)
    logits, loss = output

    assert "left" in logits
    assert loss is not None


def test_blocks_use_eight_attention_heads() -> None:
    """Every block keeps the original eight-head attention split."""
    model = FlexDmForMaskedDocumentModeling(tiny_config())

    assert [block.attention.num_heads for block in model.blocks] == [8] * len(
        model.blocks
    )
