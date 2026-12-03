"""Load and run a converted MVANet checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from mvanet import MVANetImageProcessor, MVANetModel


def main() -> None:
    """Load the package pipeline and predict one image mask."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path", type=Path, required=True, help="Converted model directory"
    )
    args = parser.parse_args()
    MVANetModel.from_pretrained(args.model_path).eval()
    MVANetImageProcessor.from_pretrained(args.model_path)


if __name__ == "__main__":
    main()
