import sys
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
checker = SimpleNamespace(
    **run_path(str(ROOT / "scripts" / "check_hub_card_metadata.py"))
)


def test_validates_every_card_without_authentication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contents: list[str] = []

    class FakeRepoCard:
        def __init__(self, content: str) -> None:
            contents.append(content)

        def validate(self) -> None:
            return None

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(RepoCard=FakeRepoCard)
    )
    card_paths = [tmp_path / "README.md", tmp_path / "variant" / "README.md"]
    for index, path in enumerate(card_paths):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"---\nlicense: other\ncard: {index}\n---\n", encoding="utf-8")

    checker.validate_cards(card_paths)

    assert contents == [path.read_text(encoding="utf-8") for path in card_paths]
