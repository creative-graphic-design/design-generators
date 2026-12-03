"""Create the fixed synthetic RGB images used by BiRefNet parity checks."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

IMAGE_SIZE = (1024, 1024)


def foreground_image() -> Image.Image:
    """Create a foreground silhouette against a simple two-color background."""
    image = Image.new("RGB", IMAGE_SIZE, (135, 196, 224))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 680, 1024, 1024), fill=(71, 125, 76))
    draw.ellipse((380, 160, 640, 420), fill=(238, 183, 133))
    draw.polygon(((340, 380), (680, 380), (790, 900), (230, 900)), fill=(43, 62, 88))
    draw.polygon(((340, 900), (500, 900), (450, 1024), (260, 1024)), fill=(35, 38, 46))
    draw.polygon(((540, 900), (700, 900), (800, 1024), (600, 1024)), fill=(35, 38, 46))
    return image


def fine_boundary_image() -> Image.Image:
    """Create thin branches and leaf edges against a textured background."""
    image = Image.new("RGB", IMAGE_SIZE, (191, 207, 181))
    draw = ImageDraw.Draw(image)
    for row in range(0, 1024, 64):
        shade = 183 + row % 32
        draw.line((0, row, 1024, row), fill=(shade, shade + 5, shade - 8), width=2)

    draw.line((80, 1024, 520, 80), fill=(72, 53, 39), width=28)
    for x, y, radius in (
        (240, 610, 88),
        (370, 432, 76),
        (480, 250, 63),
        (740, 380, 96),
    ):
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius), fill=(42, 111, 61)
        )
        draw.ellipse(
            (x - radius // 2, y - radius // 2, x + radius // 2, y + radius // 2),
            fill=(74, 148, 79),
        )

    for offset in range(0, 420, 24):
        draw.line(
            (440 + offset, 430 - offset, 700 + offset, 220 - offset),
            fill=(73, 59, 43),
            width=4,
        )

    return image


def cluttered_image() -> Image.Image:
    """Create overlapping shapes with edges and colors across the full frame."""
    image = Image.new("RGB", IMAGE_SIZE, (195, 186, 167))
    draw = ImageDraw.Draw(image)
    colors = ((172, 72, 62), (57, 99, 137), (214, 159, 63), (83, 125, 81))
    for index in range(12):
        x = 30 + (index * 173) % 850
        y = 40 + (index * 271) % 850
        color = colors[index % len(colors)]
        draw.rectangle(
            (x, y, x + 210, y + 160), fill=color, outline=(35, 39, 42), width=6
        )
        draw.ellipse((x + 45, y + 25, x + 165, y + 145), fill=(225, 213, 184))
        draw.line((x, y + 150, x + 205, y + 10), fill=(35, 39, 42), width=5)

    return image


def main() -> None:
    """Write three deterministic PNG files outside the source tree."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, image in (
        ("foreground.png", foreground_image()),
        ("fine-boundary.png", fine_boundary_image()),
        ("cluttered.png", cluttered_image()),
    ):
        image.save(args.output_dir / name, format="PNG", optimize=False)


if __name__ == "__main__":
    main()
