"""Convert the released MVANet inference checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from mvanet import convert_checkpoint


def main() -> None:
    """Parse command-line arguments and convert the checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", choices=["DIS5K"], required=True)
    parser.add_argument(
        "--source-checkpoint", type=Path, required=True, help="Path to Model_80.pth"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for Transformers files",
    )
    args = parser.parse_args()
    convert_checkpoint(args.source_checkpoint, args.output_dir)


if __name__ == "__main__":
    main()
