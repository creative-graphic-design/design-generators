"""Convert one verified BiRefNet-V2 checkpoint for Hub publication."""

from __future__ import annotations

import argparse
from pathlib import Path

from birefnet_v2.conversion import CHECKPOINTS, convert_checkpoint


def main(argv: list[str] | None = None) -> int:
    """Convert the selected checkpoint into the requested output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        choices=tuple(CHECKPOINTS),
        required=True,
        help="Verified checkpoint record to convert.",
    )
    parser.add_argument(
        "--source-checkpoint",
        type=Path,
        required=True,
        help="Downloaded source checkpoint file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for the serialized model and processor.",
    )
    args = parser.parse_args(argv)
    convert_checkpoint(args.source_checkpoint, args.output_dir, args.checkpoint)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
