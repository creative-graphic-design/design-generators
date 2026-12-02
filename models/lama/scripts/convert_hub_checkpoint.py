"""Convert the pinned LaMa checkpoint for Hub publication."""

from __future__ import annotations

import argparse
from pathlib import Path

from lama import LamaConfig
from lama.conversion import convert_original_checkpoint_archive

SOURCE_REVISION = "05cb2be7f8dbe6ca7c6e78f4fc827a4b2baaa4a9"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-checkpoint",
        type=Path,
        required=True,
        help="Path to the released big-lama checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for converted model and processor files.",
    )
    args = parser.parse_args()
    convert_original_checkpoint_archive(
        source_archive=args.source_checkpoint,
        output_dir=args.output_dir,
        config=LamaConfig(source_checkpoint_revision=SOURCE_REVISION),
    )


if __name__ == "__main__":
    main()
