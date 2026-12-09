"""Convert the pinned upstream BiRefNet-V2 DIS5K checkpoint."""

from __future__ import annotations

import hashlib
import urllib.request
from importlib.resources import files
from pathlib import Path

import torch
from jaxtyping import Shaped

from .configuration_birefnet_v2 import BiRefNetV2Config
from .image_processing_birefnet_v2 import BiRefNetV2ImageProcessor
from .modeling_birefnet_v2 import BiRefNetV2Model

CHECKPOINT_FILENAME = "BiRefNet-V2-DIS-epoch_32.pth"
DINOV3_LICENSE_FILENAME = "DINOV3-LICENSE.md"
CHECKPOINT_URL = "https://github.com/ZhengPeng7/BiRefNet-V2/releases/download/weights/BiRefNet-V2-DIS-epoch_32.pth"
CHECKPOINT_SHA256 = "bde8ef14d1ba75c37da4fdd5fde27c5bd42539936e4694d01b39a441742cbea0"


def convert_checkpoint(source_path: str | Path, output_dir: str | Path) -> Path:
    """Strictly load the original checkpoint and save Transformers artifacts."""
    source = torch.load(source_path, map_location="cpu", weights_only=True)
    if not isinstance(source, dict) or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor)
        for key, value in source.items()
    ):
        raise TypeError("The source checkpoint must be a flat tensor state dictionary")

    source = normalize_source_keys(source)
    model = BiRefNetV2Model(BiRefNetV2Config())
    expected = model.state_dict()
    # The reference checkpoint omits timm's deterministic non-persistent RoPE periods.
    derived_buffer_keys = {"bb.model.rope.periods"} & expected.keys() - source.keys()
    for key in derived_buffer_keys:
        source[key] = expected[key]

    missing = sorted(expected.keys() - source.keys())
    unexpected = sorted(source.keys() - expected.keys())
    mismatched = sorted(
        key
        for key in expected.keys() & source.keys()
        if expected[key].shape != source[key].shape
    )
    if missing or unexpected or mismatched:
        raise ValueError(
            f"Checkpoint key mismatch: missing={missing}, unexpected={unexpected}, "
            f"shape_mismatch={mismatched}"
        )

    model.load_state_dict(source, strict=True)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(destination, safe_serialization=True)
    BiRefNetV2ImageProcessor().save_pretrained(destination)
    license_text = files("birefnet_v2").joinpath(DINOV3_LICENSE_FILENAME).read_bytes()
    (destination / DINOV3_LICENSE_FILENAME).write_bytes(license_text)

    return destination


def normalize_source_keys(
    source: dict[str, Shaped[torch.Tensor, "..."]],
) -> dict[str, Shaped[torch.Tensor, "..."]]:
    """Remove the distributed and compile prefixes used by reference inference."""
    normalized: dict[str, Shaped[torch.Tensor, "..."]] = {}
    for key, value in source.items():
        prefix_length = 0
        for prefix in ("module.", "_orig_mod."):
            if key[prefix_length:].startswith(prefix):
                prefix_length += len(prefix)

        normalized_key = key[prefix_length:]
        if normalized_key in normalized:
            raise ValueError(
                f"Checkpoint key normalization collision: {normalized_key}"
            )

        normalized[normalized_key] = value

    return normalized


def download_and_convert(output_dir: str | Path, cache_dir: str | Path) -> Path:
    """Download, verify, and convert the pinned public checkpoint."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    checkpoint_path = cache / CHECKPOINT_FILENAME
    if not checkpoint_path.is_file() or _sha256(checkpoint_path) != CHECKPOINT_SHA256:
        urllib.request.urlretrieve(CHECKPOINT_URL, checkpoint_path)

    if _sha256(checkpoint_path) != CHECKPOINT_SHA256:
        raise ValueError(f"Checkpoint checksum mismatch: {checkpoint_path}")

    return convert_checkpoint(checkpoint_path, output_dir)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()
