from __future__ import annotations

import tomllib
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest

from birefnet_v2.conversion import CHECKPOINTS, DINOV3_LICENSE_FILENAME

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "models" / "birefnet-v2"


def test_hub_sources_match_verified_records_and_include_dinov3_license() -> None:
    metadata = tomllib.loads((PACKAGE / "pyproject.toml").read_text())
    config = metadata["tool"]["design-generators"]["hub-publisher"]
    sources = config["weights"]["sources"]

    assert config["repo-id"] == "creative-graphic-design/birefnet-v2-dis"
    assert {source["name"] for source in sources} == set(CHECKPOINTS) - {"dis5k_7b"}
    assert len(sources) == 8
    expected_output_files = {
        "config.json",
        "model.safetensors",
        "preprocessor_config.json",
        DINOV3_LICENSE_FILENAME,
    }
    for source in sources:
        checkpoint = CHECKPOINTS[source["name"]]
        assert source["source-url"] == checkpoint.url
        assert source["source-sha256"] == checkpoint.sha256
        assert source["output-directory"] == f"checkpoints/{checkpoint.name}"
        assert set(source["output-files"]) == expected_output_files


def test_hub_converter_forwards_cli_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    namespace = run_path(str(PACKAGE / "scripts" / "convert_for_hub.py"))
    calls: list[tuple[Path, Path, str]] = []
    monkeypatch.setitem(
        namespace["main"].__globals__,
        "convert_checkpoint",
        lambda source, output, checkpoint: calls.append((source, output, checkpoint)),
    )

    result = namespace["main"](
        [
            "--checkpoint",
            "dis5k_l",
            "--source-checkpoint",
            "source.pth",
            "--output-dir",
            "converted",
        ]
    )

    assert result == 0
    assert calls == [(Path("source.pth"), Path("converted"), "dis5k_l")]


def test_hub_smoke_test_loads_model_and_processor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    namespace = run_path(str(PACKAGE / "scripts" / "smoke_test_for_hub.py"))
    calls: list[tuple[str, Path]] = []
    monkeypatch.setitem(
        namespace["main"].__globals__,
        "BiRefNetV2Model",
        SimpleNamespace(from_pretrained=lambda path: calls.append(("model", path))),
    )
    monkeypatch.setitem(
        namespace["main"].__globals__,
        "BiRefNetV2ImageProcessor",
        SimpleNamespace(from_pretrained=lambda path: calls.append(("processor", path))),
    )

    result = namespace["main"](["--model-path", "converted"])

    assert result == 0
    assert calls == [
        ("model", Path("converted")),
        ("processor", Path("converted")),
    ]
