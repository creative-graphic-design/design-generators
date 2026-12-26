import ast
from pathlib import Path
from typing import Final


ROOT: Final[Path] = Path(__file__).parents[3]


def test_readme_includes_reproducible_vendor_parity_commands():
    model_dir = ROOT / "models" / "layout-corrector"
    text = (model_dir / "README.md").read_text(encoding="utf-8")
    reproducing = (model_dir / "REPRODUCING.md").read_text(encoding="utf-8")
    asset_wrapper = (model_dir / "reproduce" / "get-assets.sh").read_text(
        encoding="utf-8"
    )
    parity_wrapper = (model_dir / "reproduce" / "run-parity-checks.sh").read_text(
        encoding="utf-8"
    )
    smoke_wrapper = (model_dir / "reproduce" / "smoke-test-loading.sh").read_text(
        encoding="utf-8"
    )

    assert "## Reproducibility" in text
    assert (
        "Layout-Corrector refines candidate layouts by running a training-free "
        "correction stage on top of [LayoutDM](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-dm/README.md)"
        in text
    )
    assert (
        "pipe = LayoutCorrectorPipeline(layout_dm=layout_dm, corrector=corrector)"
        in text
    )
    assert "return_intermediates=True" in text
    assert "Layout-Corrector confidence score" in text
    assert (
        "https://github.com/creative-graphic-design/design-generators/blob/main/"
        "models/layout-corrector/REPRODUCING.md" in text
    )
    assert (
        "This guide reproduces the original-implementation agreement checks"
        in reproducing
    )
    assert "bash models/layout-corrector/reproduce/get-assets.sh" in reproducing
    assert (
        "uv run --package layout-corrector --extra download "
        "models/layout-corrector/scripts/download_original.py \\\n"
        "    --output-dir .cache/layout-corrector/original" in asset_wrapper
    )
    assert (
        "uv run --package layout-dm --extra download "
        "models/layout-dm/scripts/download_original.py \\\n"
        "    --output-dir .cache/layout-dm/original" in asset_wrapper
    )
    assert (
        "git submodule update --init vendor/layout-corrector vendor/layout-dm" in text
        or "git submodule update --init vendor/layout-corrector vendor/layout-dm"
        in reproducing
    )
    assert "models/layout-corrector/tests/vendor_parity" in reproducing
    assert (
        'bash models/layout-corrector/reproduce/run-parity-checks.sh "$GPU_INDEX"'
        in reproducing
    )
    assert 'export CUDA_VISIBLE_DEVICES="$1"' in parity_wrapper
    assert (
        "uv run --package layout-corrector --extra vendor --with pytest pytest \\\n"
        "    models/layout-corrector/tests/vendor_parity \\\n"
        "    -q -m vendor_parity -s" in parity_wrapper
    )
    assert "bash models/layout-corrector/reproduce/smoke-test-loading.sh" in reproducing
    assert (
        "uv run --package layout-corrector "
        "models/layout-corrector/scripts/smoke_from_pretrained.py \\\n"
        "    --path .cache/layout-corrector/converted/layout-corrector-rico25-smoke"
        in smoke_wrapper
    )


def test_scripts_have_module_docstrings():
    scripts_dir = ROOT / "models" / "layout-corrector" / "scripts"
    for path in scripts_dir.glob("*.py"):
        module = ast.parse(path.read_text(encoding="utf-8"))
        assert ast.get_docstring(module), path
