"""Load one converted BiRefNet-V2 model and processor from disk."""

from __future__ import annotations

import argparse
from pathlib import Path

from birefnet_v2 import BiRefNetV2ImageProcessor, BiRefNetV2Model


def main(argv: list[str] | None = None) -> int:
    """Verify that the converted model and processor load with from_pretrained."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Converted checkpoint directory to load.",
    )
    args = parser.parse_args(argv)
    BiRefNetV2Model.from_pretrained(args.model_path)
    BiRefNetV2ImageProcessor.from_pretrained(args.model_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
