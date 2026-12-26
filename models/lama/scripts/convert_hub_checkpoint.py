"""Convert the pinned LaMa checkpoint for Hub publication."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Final

from lama import LamaConfig
from lama.conversion import convert_original_checkpoint_archive

SOURCE_REVISION = "05cb2be7f8dbe6ca7c6e78f4fc827a4b2baaa4a9"
CKPT: Final[str] = "fccb7adffd53ec0974ee5503c3731c2c2f1e7e07856fd9228cdcc0b46fd5d423"
CFG_SHA: Final[str] = "4fdeed49926e13b101c4dd9e193acec9e58677dfdb4ba49dd6a3a8927964e2a7"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        choices=["big-lama"],
        required=True,
        help="Name of the released checkpoint.",
    )
    parser.add_argument(
        "--source-checkpoint",
        type=Path,
        required=True,
        help="Path to the released big-lama archive.",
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
        expected_checkpoint_sha256=CKPT,
        expected_config_sha256=CFG_SHA,
    )


if __name__ == "__main__":
    main()
