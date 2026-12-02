"""Convert the released big-lama Lightning checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from lama import LamaConfig, convert_original_checkpoint


def parse_args() -> argparse.Namespace:
    """Parse conversion options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Path to best.ckpt."
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Converted model directory."
    )
    parser.add_argument(
        "--source-revision",
        default="unspecified",
        help="Pinned source model repository revision. Default: %(default)s",
    )
    return parser.parse_args()


def main() -> None:
    """Convert tensors and write a local Transformers model directory."""
    args = parse_args()
    report = convert_original_checkpoint(
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        config=LamaConfig(source_checkpoint_revision=args.source_revision),
    )
    print(report)


if __name__ == "__main__":
    main()
