"""Compare all converted checkpoints with the pinned BiRefNet reference."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from typing import Final, TypeAlias, cast

import torch
from birefnet import CHECKPOINTS, BiRefNetImageProcessor, BiRefNetModel
from huggingface_hub import hf_hub_download
from jaxtyping import Float
from PIL import Image
from safetensors.torch import load_file

MAX_MASK_ERROR: Final[float] = 1e-4
MIN_BINARY_AGREEMENT: Final[float] = 0.9999
CONFIG_PATH: Final[Path] = Path(__file__).resolve().parents[1] / "pyproject.toml"
PROC_ROOT: Final[Path] = Path(Path(__file__).resolve().anchor) / "proc"
_REFERENCE_CONFIG: type | None = None
MIN_AVAILABLE_MEMORY: Final[int] = 1536 * 1024**2
JSONValue: TypeAlias = (
    str | int | float | bool | None | list["JSONValue"] | dict[str, "JSONValue"]
)


def compare(
    reference: Float[torch.Tensor, ...],
    candidate: Float[torch.Tensor, ...],
) -> dict[str, float | bool]:
    difference = (reference - candidate).abs()
    agreement = (reference >= 0.5) == (candidate >= 0.5)
    maximum_error = float(difference.max())
    binary_agreement = float(agreement.float().mean())
    return {
        "max_absolute_error": maximum_error,
        "binary_pixel_agreement": binary_agreement,
        "passed": maximum_error <= MAX_MASK_ERROR
        and binary_agreement >= MIN_BINARY_AGREEMENT,
    }


def load_weight_sources() -> dict[str, dict[str, str]]:
    """Read pinned URLs and expected SHA-256 values from publisher metadata."""
    config = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    sources = config["tool"]["design-generators"]["hub-publisher"]["weights"]["sources"]
    return {source["name"]: source for source in sources}


def install_reference_config(vendor_repo: Path, backbone: str) -> type[torch.nn.Module]:
    """Select the upstream Swin size before constructing the reference model."""
    global _REFERENCE_CONFIG

    sys.path.insert(0, str(vendor_repo))
    config_module = importlib.import_module("config")
    model_module = importlib.import_module("models.birefnet")
    decoder_module = importlib.import_module("models.modules.decoder_blocks")
    lateral_module = importlib.import_module("models.modules.lateral_blocks")

    if _REFERENCE_CONFIG is None:
        _REFERENCE_CONFIG = config_module.Config

    base_config = _REFERENCE_CONFIG
    source_backbone = (
        "swin_v1_t" if backbone == "swin_tiny_patch4_window7_224" else "swin_v1_l"
    )
    source_channels = (
        [768, 384, 192, 96] if source_backbone == "swin_v1_t" else [1536, 768, 384, 192]
    )

    class VariantConfig(base_config):
        """Set the reference's Swin architecture for one checkpoint."""

        def __init__(self) -> None:
            super().__init__()
            self.bb = source_backbone
            self.lateral_channels_in_collection = [
                value * 2 if self.mul_scl_ipt == "cat" else value
                for value in source_channels
            ]
            self.cxt = (
                self.lateral_channels_in_collection[1:][::-1][-self.cxt_num :]
                if self.cxt_num
                else []
            )

    config_attribute = "Config"
    for module in (config_module, model_module, decoder_module, lateral_module):
        setattr(module, config_attribute, VariantConfig)

    model_attribute = "BiRefNet"
    return cast(type[torch.nn.Module], getattr(model_module, model_attribute))


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a checkpoint or input image."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def _wait_for_checkpoint(name: str, command: list[str]) -> None:
    process = subprocess.Popen(command)
    peak_rss = 0
    while process.poll() is None:
        available = _memory_field(PROC_ROOT / "meminfo", "MemAvailable:")
        try:
            peak_rss = max(
                peak_rss,
                _memory_field(PROC_ROOT / str(process.pid) / "status", "VmRSS:"),
            )
        except FileNotFoundError:
            break
        if available < MIN_AVAILABLE_MEMORY:
            process.terminate()
            process.wait(timeout=30)
            raise SystemExit(
                f"Checkpoint {name} stopped at the 1.5 GiB RAM floor; "
                f"MemAvailable={available} bytes, "
                f"peak process RSS={peak_rss} bytes"
            )

        time.sleep(5)

    if process.returncode:
        raise SystemExit(f"Checkpoint {name} process exited {process.returncode}")


def compare_checkpoint(
    *,
    name: str,
    vendor_repo: Path,
    source_path: Path,
    converted_root: Path,
    images: list[Path],
) -> dict[str, JSONValue]:
    """Load one checkpoint pair and compare its three fixed input masks."""
    checkpoint = CHECKPOINTS[name]
    reference_class = install_reference_config(vendor_repo, checkpoint.backbone)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    reference = reference_class(bb_pretrained=False).eval().to(device)
    reference.load_state_dict(load_file(source_path, device="cpu"), strict=True)
    processor = BiRefNetImageProcessor(size=checkpoint.image_size)
    reference_masks: list[Float[torch.Tensor, "batch 1 height width"]] = []

    # Keep one model resident at a time in CPU-only validation.
    with torch.inference_mode():
        for image_path in images:
            image = Image.open(image_path).convert("RGB")
            pixel_values = processor(images=image, return_tensors="pt")[
                "pixel_values"
            ].to(device)
            reference_masks.append(reference(pixel_values)[-1].sigmoid().cpu())

    del reference
    gc.collect()
    torch.cuda.empty_cache()
    package = (
        BiRefNetModel.from_pretrained(converted_root / name, local_files_only=True)
        .eval()
        .to(device)
    )
    comparisons: list[dict[str, JSONValue]] = []

    with torch.inference_mode():
        for image_path, reference_mask in zip(images, reference_masks, strict=True):
            image = Image.open(image_path).convert("RGB")
            pixel_values = processor(images=image, return_tensors="pt")[
                "pixel_values"
            ].to(device)
            package_logits = package(pixel_values=pixel_values).logits
            metrics = compare(reference_mask, package_logits.sigmoid().cpu())
            comparisons.append(
                {
                    "image": image_path.name,
                    "image_sha256": sha256_file(image_path),
                    **metrics,
                }
            )

    result: dict[str, JSONValue] = {
        "revision": checkpoint.revision,
        "source_sha256": sha256_file(source_path),
        "comparisons": comparisons,
        "passed": all(bool(item["passed"]) for item in comparisons),
    }
    del package, processor, reference_masks
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> None:
    """Load each pinned source and record the output parity result matrix."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vendor-repo",
        type=Path,
        required=True,
        help="Pinned BiRefNet source checkout",
    )
    parser.add_argument(
        "--converted-root",
        type=Path,
        required=True,
        help="Root containing all converted checkpoint directories",
    )
    parser.add_argument(
        "--images",
        type=Path,
        nargs=3,
        required=True,
        help="Three fixed 1024×1024 RGB images",
    )
    parser.add_argument("--output", type=Path, required=True, help="JSON result path")
    parser.add_argument("--checkpoint", choices=CHECKPOINTS, help=argparse.SUPPRESS)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sources = load_weight_sources()
    results: dict[str, dict[str, JSONValue]] = {}

    checkpoint_dir = args.output.with_suffix(".checkpoints")
    if not args.checkpoint:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for name in (args.checkpoint,) if args.checkpoint else CHECKPOINTS:
        checkpoint = CHECKPOINTS[name]
        source = sources[name]
        source_path = Path(
            hf_hub_download(
                repo_id=checkpoint.repository,
                filename="model.safetensors",
                revision=checkpoint.revision,
                token=False,
            )
        )
        if sha256_file(source_path) != source["source-sha256"]:
            raise RuntimeError(f"Pinned source SHA-256 differs for {name}")

        if not args.checkpoint:
            checkpoint_output = checkpoint_dir / f"{name}.json"
            command = [
                sys.executable,
                *sys.argv,
                "--checkpoint",
                name,
                "--output",
                str(checkpoint_output),
            ]
            _wait_for_checkpoint(name, command)

            results[name] = json.loads(checkpoint_output.read_text())["results"][name]
            continue

        results[name] = compare_checkpoint(
            name=name,
            vendor_repo=args.vendor_repo,
            source_path=source_path,
            converted_root=args.converted_root,
            images=args.images,
        )

    payload = {
        "device": device.type.upper(),
        "torch": torch.__version__,
        "criteria": {
            "sigmoid_mask_max_absolute_error": MAX_MASK_ERROR,
            "thresholded_pixel_agreement": MIN_BINARY_AGREEMENT,
            "threshold": 0.5,
        },
        "results": results,
        "passed": all(bool(result["passed"]) for result in results.values()),
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if not payload["passed"]:
        raise SystemExit(
            "BiRefNet output parity did not meet the predeclared criterion"
        )


def _memory_field(path: Path, field: str) -> int:
    lines = path.read_text().splitlines()
    value = next(line.split()[1] for line in lines if line.startswith(field))
    return int(value) * 1024


if __name__ == "__main__":
    main()
