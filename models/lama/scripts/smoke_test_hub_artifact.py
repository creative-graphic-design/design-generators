"""Load the converted LaMa Hub artifact through the public pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from lama import LamaPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Directory containing the converted model and processor files.",
    )
    args = parser.parse_args()
    pipeline = LamaPipeline.from_pretrained(args.model_path, local_files_only=True)
    if pipeline.model.training:
        raise RuntimeError("loaded LaMa pipeline must be in evaluation mode")


if __name__ == "__main__":
    main()
