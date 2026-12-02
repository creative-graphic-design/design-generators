"""Check checkpoint-specific Hub model cards."""

from birefnet.model_card import build_birefnet_model_card


def test_checkpoint_card_uses_checkpoint_license_and_pending_parity() -> None:
    card = build_birefnet_model_card("BiRefNet_HR")
    model_index = card.data.to_dict()["model_index"]
    metric = model_index[0]["results"][0]["metrics"][0]

    assert card.data.to_dict()["license"] == "mit"
    assert model_index[0]["name"] == "BiRefNet BiRefNet_HR"
    assert metric["value"] == "not-verified"
    assert "checkpoints/BiRefNet_HR" in card.content


def test_checkpoint_card_marks_unspecified_license_as_other() -> None:
    card = build_birefnet_model_card("BiRefNet-DIS5K-TR_TEs")

    assert card.data.to_dict()["license"] == "other"
    assert "checkpoint card does not specify a license" in card.content
