from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_readme_contains_required_layout_detr_contracts():
    text = (ROOT / "README.md").read_text(encoding="utf-8")

    assert "creative-graphic-design/layout-detr-ad-banner" in text
    assert "### Parity Results" in text
    assert "tolerance-verified" in text
    assert "852 loaded keys" in text
    assert "max_abs=1.49e-7" in text
    assert "max_abs=1.19e-7" in text
    assert "https://github.com/salesforce/LayoutDETR" in text
    assert "```bibtex" in text


def test_reproducing_has_ordered_commands():
    text = (ROOT / "REPRODUCING.md").read_text(encoding="utf-8")

    expected_commands = [
        "bash models/layout-detr/reproduce/get-assets.sh",
        'bash models/layout-detr/reproduce/generate-references.sh "$GPU_ID"',
        'bash models/layout-detr/reproduce/convert-checkpoints.sh "$GPU_ID"',
        "bash models/layout-detr/reproduce/smoke-test-loading.sh",
        'bash models/layout-detr/reproduce/run-parity-checks.sh "$GPU_ID"',
    ]
    positions = [text.index(command) for command in expected_commands]

    assert positions == sorted(positions)
    assert (
        "Workflow order: get assets, check data, generate references, convert checkpoints, "
        "smoke-test loading, then run parity checks." in text
    )
    parity_wrapper = (ROOT / "reproduce" / "run-parity-checks.sh").read_text(
        encoding="utf-8"
    )
    assert "PARITY_REQUIRE=1" in parity_wrapper
    assert "from_pretrained" in text
