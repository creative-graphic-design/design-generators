"""Check checkpoint-specific Hub model cards."""

from birefnet.model_card import build_birefnet_model_card


def test_checkpoint_card_uses_shared_destination_and_unverified_parity() -> None:
    card = build_birefnet_model_card("BiRefNet_HR")
    model_index = card.data.to_dict()["model_index"]
    metric = model_index[0]["results"][0]["metrics"][0]

    assert card.data.to_dict()["license"] == "mit"
    assert model_index[0]["name"] == "BiRefNet BiRefNet_HR"
    assert metric["value"] == "not-verified"
    assert "checkpoints/BiRefNet_HR" in card.content
