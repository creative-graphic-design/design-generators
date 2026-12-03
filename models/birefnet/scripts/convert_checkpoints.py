"""Convert one or all pinned BiRefNet checkpoints to local Transformers artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

from birefnet import CHECKPOINTS, convert_checkpoint, convert_checkpoint_file


def main() -> None:
    """Parse conversion options and write converted model artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        choices=(*CHECKPOINTS, "all"),
        default="all",
        help="Pinned checkpoint name or all; default: all",
    )
    parser.add_argument(
        "--source-checkpoint",
        type=Path,
        help="Local source safetensors file; default: download pinned sources",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Destination for one checkpoint; required with --source-checkpoint",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(".cache") / "birefnet" / "converted",
        help="Output root for the all-checkpoint conversion; default: .cache/birefnet/converted",
    )
    args = parser.parse_args()
    if args.source_checkpoint is not None:
        if args.checkpoint == "all" or args.output_dir is None:
            parser.error(
                "--source-checkpoint requires one --checkpoint and --output-dir"
            )

        convert_checkpoint_file(
            args.checkpoint, args.source_checkpoint, args.output_dir
        )
        return

    if args.output_dir is not None:
        if args.checkpoint == "all":
            parser.error("--output-dir requires one --checkpoint")

        convert_checkpoint(args.checkpoint, args.output_dir)
        return

    names = list(CHECKPOINTS) if args.checkpoint == "all" else [args.checkpoint]
    for name in names:
        convert_checkpoint(name, args.output_root / name.replace("/", "--"))


if __name__ == "__main__":
    main()
