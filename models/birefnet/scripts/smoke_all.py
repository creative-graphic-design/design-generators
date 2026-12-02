"""Load every converted BiRefNet checkpoint from its local artifact directory."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

from birefnet import CHECKPOINTS, BiRefNetImageProcessor, BiRefNetModel


def main() -> None:
    """Round-trip each checkpoint's model and image processor from disk."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--converted-root", type=Path, required=True)
    args = parser.parse_args()
    for name in CHECKPOINTS:
        model_path = args.converted_root / name
        BiRefNetModel.from_pretrained(model_path, local_files_only=True)
        BiRefNetImageProcessor.from_pretrained(model_path, local_files_only=True)
        gc.collect()


if __name__ == "__main__":
    main()
