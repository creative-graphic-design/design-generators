"""Load one local converted BiRefNet checkpoint with the package API."""

from __future__ import annotations

import argparse
from pathlib import Path

from birefnet import BiRefNetImageProcessor, BiRefNetModel


def main() -> None:
    """Load model and image processor files from a converted checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Local directory containing config.json, model.safetensors, and preprocessor_config.json",
    )
    args = parser.parse_args()
    BiRefNetModel.from_pretrained(args.model_path, local_files_only=True)
    BiRefNetImageProcessor.from_pretrained(args.model_path, local_files_only=True)


if __name__ == "__main__":
    main()
