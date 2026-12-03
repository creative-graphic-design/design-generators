"""Validate changed Hugging Face model card metadata against Hub rules."""

import argparse
from pathlib import Path


def validate_cards(paths: list[Path]) -> None:
    from huggingface_hub import RepoCard

    for path in paths:
        RepoCard(path.read_text(encoding="utf-8")).validate()
        print(f"Validated Hugging Face card metadata: {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cards", nargs="+", type=Path)
    args = parser.parse_args()
    validate_cards(args.cards)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
