from __future__ import annotations

import sys
from pathlib import Path
from runpy import run_path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_hub_converter_accepts_publisher_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = SCRIPTS / "convert_hub_checkpoint.py"
    namespace = run_path(str(script))
    calls: list[tuple[Path, Path]] = []
    monkeypatch.setitem(
        namespace["main"].__globals__,
        "convert_original_checkpoint_archive",
        lambda *, source_archive, output_dir, **_: calls.append(
            (source_archive, output_dir)
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--checkpoint",
            "big-lama",
            "--source-checkpoint",
            "big-lama.zip",
            "--output-dir",
            "converted",
        ],
    )

    namespace["main"]()

    assert calls == [(Path("big-lama.zip"), Path("converted"))]
