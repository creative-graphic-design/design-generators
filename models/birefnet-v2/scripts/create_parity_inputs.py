"""Generate deterministic synthetic images for BiRefNet-V2 parity checks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def create_parity_inputs(output_dir: str | Path, size: int = 1024) -> tuple[Path, ...]:
    """Write the fixed subject, fine-edge, and clutter parity images."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    subject = Image.new("RGB", (size, size), "#b7c5cc")
    drawing = ImageDraw.Draw(subject)
    drawing.rectangle((0, size * 2 // 3, size - 1, size - 1), fill="#55745f")
    drawing.ellipse(
        (size * 0.34, size * 0.18, size * 0.66, size * 0.81), fill="#d58d4f"
    )
    drawing.ellipse(
        (size * 0.41, size * 0.25, size * 0.46, size * 0.30), fill="#232323"
    )
    drawing.ellipse(
        (size * 0.54, size * 0.25, size * 0.59, size * 0.30), fill="#232323"
    )
    drawing.polygon(
        (
            (size * 0.42, size * 0.54),
            (size * 0.59, size * 0.54),
            (size * 0.51, size * 0.64),
        ),
        fill="#8b382f",
    )
    subject_path = destination / "subject.png"
    subject.save(subject_path)

    fine_edges = Image.new("RGB", (size, size), "#e9e6df")
    drawing = ImageDraw.Draw(fine_edges)
    drawing.ellipse(
        (size * 0.16, size * 0.16, size * 0.84, size * 0.84),
        outline="#243c56",
        width=max(1, size // 341),
    )
    drawing.ellipse(
        (size * 0.25, size * 0.25, size * 0.75, size * 0.75),
        outline="#c24e38",
        width=max(1, size // 512),
    )
    drawing.line(
        (size // 2, size // 13, size // 2, size * 11 // 12), fill="#191919", width=1
    )
    drawing.line(
        (size // 13, size // 2, size * 11 // 12, size // 2), fill="#191919", width=1
    )
    drawing.polygon(
        (
            (size // 2, size // 9),
            (size * 53 // 100, size * 47 // 100),
            (size // 2, size // 2),
            (size * 47 // 100, size * 47 // 100),
        ),
        fill="#eabf42",
    )
    edge_path = destination / "fine-edges.png"
    fine_edges.save(edge_path)

    generator = np.random.default_rng(20261207)
    clutter_pixels = generator.integers(32, 232, size=(size, size, 3), dtype=np.uint8)
    clutter = Image.fromarray(clutter_pixels, mode="RGB")
    drawing = ImageDraw.Draw(clutter)
    palette = ("#315d77", "#bc573f", "#d6a93b", "#657c59", "#7c5b87", "#d17b44")
    cell = max(1, size // 8)
    for row in range(8):
        for column in range(8):
            left = column * cell + cell // 16
            top = row * cell + cell // 16
            right = min(
                size - 1,
                left + cell * 7 // 8 + ((row + column) % 3) * max(1, cell // 32),
            )
            bottom = min(
                size - 1,
                top + cell * 13 // 16 + ((row * 2 + column) % 4) * max(1, cell // 32),
            )
            box = (left, top, right, bottom)
            color = palette[(row * 3 + column * 5) % len(palette)]
            if (row + column) % 2:
                drawing.ellipse(box, fill=color)
            else:
                drawing.rectangle(box, fill=color)
    clutter_path = destination / "clutter.png"
    clutter.save(clutter_path)

    return subject_path, edge_path, clutter_path


def main() -> None:
    """Parse destination and image size, then create parity fixtures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--size", type=int, default=1024)
    args = parser.parse_args()
    create_parity_inputs(args.output_dir, args.size)


if __name__ == "__main__":
    main()
