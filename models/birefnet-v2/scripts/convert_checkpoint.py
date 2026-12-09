"""Convert a released BiRefNet-V2 checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from birefnet_v2.conversion import download_and_convert


def main() -> None:
    """Parse destination and convert the public checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_name")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".cache") / "birefnet-v2" / "source",
    )
    args = parser.parse_args()
    download_and_convert(args.checkpoint_name, args.output_dir, args.cache_dir)


if __name__ == "__main__":
    main()
