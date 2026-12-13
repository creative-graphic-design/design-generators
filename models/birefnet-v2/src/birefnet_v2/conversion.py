"""Convert released BiRefNet-V2 checkpoints."""

from __future__ import annotations

import hashlib
import gc
import urllib.request
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import torch
from jaxtyping import Shaped

from .configuration_birefnet_v2 import BiRefNetV2Config
from .image_processing_birefnet_v2 import BiRefNetV2ImageProcessor
from .modeling_birefnet_v2 import BiRefNetV2Model

DINOV3_LICENSE_FILENAME = "DINOV3-LICENSE.md"
UPSTREAM_REPOSITORY_URL = "https://github.com/ZhengPeng7/BiRefNet-V2"
DIS5K_7B_DRIVE_FOLDER_ID = "1L1tbFVygoH4Yck_9W9L29aSZ4Kr9DGeo"
DIS5K_7B_SHA256 = "UNSET_AFTER_FIRST_MEASURED_DOWNLOAD"


@dataclass(frozen=True)
class CheckpointRecord:
    """Describe one released artifact and its architecture configuration."""

    name: str
    filename: str
    task: str
    backbone: str
    reference_backbone: str
    url: str
    sha256: str
    image_size: tuple[int, int]
    backbone_channels: int
    backbone_out_indices: tuple[int, int, int, int]
    drive_folder_id: str | None = None

    def create_config(self) -> BiRefNetV2Config:
        """Create the Transformers configuration for this checkpoint."""
        return BiRefNetV2Config(
            image_size=self.image_size,
            backbone_name=self.backbone,
            backbone_channels=self.backbone_channels,
            backbone_out_indices=self.backbone_out_indices,
        )


def _record(
    name: str,
    filename: str,
    task: str,
    backbone: str,
    reference_backbone: str,
    channels: int,
    indices: tuple[int, int, int, int],
    sha256: str,
    drive_folder_id: str | None = None,
) -> CheckpointRecord:
    return CheckpointRecord(
        name=name,
        filename=filename,
        task=task,
        backbone=backbone,
        reference_backbone=reference_backbone,
        url=(
            f"https://drive.google.com/drive/folders/{drive_folder_id}"
            if drive_folder_id
            else f"{UPSTREAM_REPOSITORY_URL}/releases/download/weights/{filename}"
        ),
        sha256=sha256,
        image_size=(1024, 1024),
        backbone_channels=channels,
        backbone_out_indices=indices,
        drive_folder_id=drive_folder_id,
    )


CHECKPOINTS: Mapping[str, CheckpointRecord] = MappingProxyType(
    {
        record.name: record
        for record in (
            _record(
                "dis5k_l",
                "BiRefNet-V2-DIS-epoch_32.pth",
                "DIS5K",
                "vit_large_patch16_dinov3.lvd1689m",
                "dino_v3_l",
                1024,
                (5, 11, 17, 23),
                "bde8ef14d1ba75c37da4fdd5fde27c5bd42539936e4694d01b39a441742cbea0",
            ),
            _record(
                "cod_l",
                "BiRefNet-V2-COD-epoch_12.pth",
                "COD",
                "vit_large_patch16_dinov3.lvd1689m",
                "dino_v3_l",
                1024,
                (5, 11, 17, 23),
                "df1bd1229151df4b5d135f0eb0268286b69970c811bf65370f855ae00c775028",
            ),
            _record(
                "hrsod_duts_l",
                "BiRefNet-V2-HRSOD_DUTS-epoch_10.pth",
                "HRSOD-DUTS",
                "vit_large_patch16_dinov3.lvd1689m",
                "dino_v3_l",
                1024,
                (5, 11, 17, 23),
                "4f46bdb8ae9e882ba2cfbc57fd274a9e7907d8231a78477ac4b010aa8efaa84f",
            ),
            _record(
                "hrsod_hu_l",
                "BiRefNet-V2-HRSOD_HU-epoch_16.pth",
                "HRSOD-HU",
                "vit_large_patch16_dinov3.lvd1689m",
                "dino_v3_l",
                1024,
                (5, 11, 17, 23),
                "b5fa4bc7e76ef5f78adad99edb6abd3b69ddb8e45e593efcd02ded436b8100d5",
            ),
            _record(
                "hrsod_dhu_l",
                "BiRefNet-V2-HRSOD_DHU-epoch_16.pth",
                "HRSOD-DHU",
                "vit_large_patch16_dinov3.lvd1689m",
                "dino_v3_l",
                1024,
                (5, 11, 17, 23),
                "38a90374aa444603de609617f618b7d16dc4ed2f9ef509d57a28f8118c1b6643",
            ),
            _record(
                "dis5k_s_plus",
                "BiRefNet-V2-DIS-bb_dino_v3_s_plus-epoch_36.pth",
                "DIS5K",
                "vit_small_plus_patch16_dinov3.lvd1689m",
                "dino_v3_s_plus",
                384,
                (3, 5, 7, 11),
                "18415a7b73bb019ea53a034100d6395df85ac3bda5bfb4893c3830db675a1100",
            ),
            _record(
                "dis5k_b",
                "BiRefNet-V2-DIS-bb_dino_v3_b-epoch_32.pth",
                "DIS5K",
                "vit_base_patch16_dinov3.lvd1689m",
                "dino_v3_b",
                768,
                (3, 5, 7, 11),
                "59d5835ab43f095a49af28a6f7fa3603b07a46ff555014db260dc7f567e5cd5a",
            ),
            _record(
                "dis5k_h_plus",
                "BiRefNet-V2-DIS-bb_dino_v3_h_plus-epoch_30.pth",
                "DIS5K",
                "vit_huge_plus_patch16_dinov3.lvd1689m",
                "dino_v3_h_plus",
                1280,
                (7, 15, 23, 31),
                "7ff5629ab167e07effa1a672e38e2d5fae6514f50be2aca24a0a151217d93e6c",
            ),
            _record(
                "dis5k_7b",
                "BiRefNet-V2-DIS-bb_dino_v3_7b-epoch_32.pth",
                "DIS5K",
                "vit_7b_patch16_dinov3.lvd1689m",
                "dino_v3_7b",
                4096,
                (9, 19, 29, 39),
                DIS5K_7B_SHA256,
                DIS5K_7B_DRIVE_FOLDER_ID,
            ),
        )
    }
)


def get_checkpoint(name: str) -> CheckpointRecord:
    """Return a release record or explain the valid record names."""
    try:
        return CHECKPOINTS[name]
    except KeyError as error:
        raise ValueError(
            f"Unknown checkpoint {name!r}; choose from {', '.join(CHECKPOINTS)}"
        ) from error


def convert_checkpoint(
    source_path: str | Path,
    output_dir: str | Path,
    checkpoint_name: str,
) -> Path:
    """Strictly load the original checkpoint and save Transformers artifacts."""
    source = torch.load(source_path, map_location="cpu", weights_only=True)
    if not isinstance(source, dict) or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor)
        for key, value in source.items()
    ):
        raise TypeError("The source checkpoint must be a flat tensor state dictionary")

    source = normalize_source_keys(source)
    checkpoint = get_checkpoint(checkpoint_name)
    model = BiRefNetV2Model(checkpoint.create_config())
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
    del source
    gc.collect()
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(destination, max_shard_size="50GB")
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


def download_and_convert(
    checkpoint_name: str,
    output_dir: str | Path,
    cache_dir: str | Path,
) -> Path:
    """Download, verify, and convert a released checkpoint."""
    checkpoint = get_checkpoint(checkpoint_name)
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    checkpoint_path = cache / checkpoint.filename
    if not checkpoint_path.is_file() or (
        checkpoint.sha256 != DIS5K_7B_SHA256
        and _sha256(checkpoint_path) != checkpoint.sha256
    ):
        if checkpoint.drive_folder_id is not None:
            download_from_drive(checkpoint, checkpoint_path)
        else:
            urllib.request.urlretrieve(checkpoint.url, checkpoint_path)

    actual_sha256 = _sha256(checkpoint_path)
    if checkpoint.sha256 == DIS5K_7B_SHA256:
        raise ValueError(
            "SHA-256 is not recorded for dis5k_7b. The measured download has "
            f"SHA-256 {actual_sha256}; set DIS5K_7B_SHA256 to this value and rerun."
        )

    if actual_sha256 != checkpoint.sha256:
        raise ValueError(f"Checkpoint checksum mismatch: {checkpoint_path}")

    return convert_checkpoint(checkpoint_path, output_dir, checkpoint_name)


def download_from_drive(checkpoint: CheckpointRecord, destination: Path) -> None:
    """Resolve an exact Google Drive filename and download only that file."""
    try:
        import gdown
    except ImportError as error:
        raise RuntimeError(
            "Google Drive acquisition requires the package 'drive' extra: "
            "uv sync --package birefnet-v2 --extra drive --extra vendor"
        ) from error

    discovered = gdown.download_folder(
        id=checkpoint.drive_folder_id,
        output=str(destination.parent),
        quiet=True,
        skip_download=True,
    )
    matches = [
        item
        for item in discovered
        if not isinstance(item, str) and Path(item.path).name == checkpoint.filename
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one Google Drive file named {checkpoint.filename!r}; "
            f"found {len(matches)}"
        )

    downloaded_path = gdown.download(
        id=matches[0].id,
        output=str(destination),
        quiet=False,
        resume=True,
    )
    if downloaded_path is None:
        raise RuntimeError(f"Google Drive download failed for {checkpoint.filename}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()
