"""Generate fixed-device references through the pinned LaMa implementation."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from jaxtyping import Shaped
from omegaconf import OmegaConf
from PIL import Image


def parse_args() -> argparse.Namespace:
    """Parse original-source paths and reference output settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vendor-dir",
        type=Path,
        default=Path("vendor") / "lama",
        help="Pinned LaMa source checkout.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Extracted big-lama directory containing config.yaml and models/best.ckpt.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory of fixed upstream image/mask pairs.",
    )
    parser.add_argument(
        "--image-suffix",
        default=".png",
        help="Image suffix paired with each *_mask*.png file. Default: %(default)s",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(".cache") / "lama" / "references" / "reference.pt",
        help="Output tensor fixture outside git.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=2,
        help="Maximum sorted upstream image/mask pairs. Default: %(default)s",
    )
    parser.add_argument(
        "--source-revision",
        default="786f5936b27fb3dacd2b1ad799e4de968ea697e7",
        help="Pinned LaMa source revision. Default: %(default)s",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="Reference device. Default: %(default)s",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    """Hash a checkpoint without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_pairs(
    input_dir: Path, suffix: str, limit: int
) -> list[
    tuple[
        str,
        Shaped[np.ndarray, "height width 3"],
        Shaped[np.ndarray, "height width"],
    ]
]:
    """Read deterministically sorted RGB image and grayscale mask pairs."""
    pairs = []
    for mask_path in sorted(input_dir.rglob("*mask*.png"))[:limit]:
        image_path = mask_path.with_name(mask_path.name.rsplit("_mask", 1)[0] + suffix)
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        pairs.append(
            (
                image_path.name,
                np.asarray(Image.open(image_path).convert("RGB")),
                np.asarray(Image.open(mask_path).convert("L")),
            )
        )
    if not pairs:
        raise FileNotFoundError(f"No upstream image/mask pairs in {input_dir}")

    rng = np.random.default_rng(590)
    odd_image = rng.integers(0, 256, size=(37, 53, 3), dtype=np.uint8)
    odd_mask = np.zeros((37, 53), dtype=np.uint8)
    odd_mask[7:26, 11:40] = 255
    pairs.append(("synthetic-odd-37x53", odd_image, odd_mask))
    return pairs


def main() -> None:
    """Run upstream preprocessing and prediction on the selected device."""
    args = parse_args()
    for path in (args.vendor_dir, args.model_dir, args.input_dir):
        if not path.exists():
            raise FileNotFoundError(path)

    torch.backends.cudnn.enabled = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA reference generation requires an available GPU")

    sys.path.insert(0, str(args.vendor_dir.resolve()))
    from saicinpainting.training.modules import make_generator

    data_path = args.vendor_dir / "saicinpainting" / "evaluation" / "data.py"
    data_spec = importlib.util.spec_from_file_location("lama_reference_data", data_path)
    if data_spec is None or data_spec.loader is None:
        raise ImportError(f"Cannot load pinned reference preprocessing at {data_path}")
    data_module = importlib.util.module_from_spec(data_spec)
    data_spec.loader.exec_module(data_module)
    pad_img_to_modulo = data_module.pad_img_to_modulo

    config_path = args.model_dir / "config.yaml"
    checkpoint_path = args.model_dir / "models" / "best.ckpt"
    config = OmegaConf.create(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    if config.training_model.concat_mask is not True:
        raise ValueError("The big-lama reference expects the mask concatenated to RGB")
    if config.training_model.get("add_noise_kwargs") is not None:
        raise ValueError("The big-lama reference does not support generator noise")

    source = OmegaConf.to_container(config.generator, resolve=True)
    if not isinstance(source, dict):
        raise TypeError("LaMa generator config must be a mapping")
    generator_config = {
        key: value for key, value in source.items() if isinstance(key, str)
    }
    if len(generator_config) != len(source):
        raise TypeError("LaMa generator config keys must be strings")

    generator = make_generator(config, **generator_config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint)
    generator_state = {
        key.removeprefix("module.").removeprefix("generator."): value
        for key, value in state_dict.items()
        if key.removeprefix("module.").startswith("generator.")
    }
    generator.load_state_dict(generator_state, strict=True)
    generator.to(device).eval()

    cases = []
    for name, image_array, mask_array in image_pairs(
        args.input_dir, args.image_suffix, args.max_images
    ):
        image = pad_img_to_modulo(
            np.asarray(image_array, dtype=np.float32).transpose(2, 0, 1) / 255, 8
        )
        mask = pad_img_to_modulo(
            (np.asarray(mask_array) > 0).astype(np.float32)[None], 8
        )
        image_tensor = torch.from_numpy(image.copy()).unsqueeze(0).to(device)
        mask_tensor = torch.from_numpy(mask.copy()).unsqueeze(0).to(device)
        binary_mask = (mask_tensor > 0).float()
        masked_image = image_tensor * (1 - binary_mask)
        generator_input = torch.cat([masked_image, binary_mask], dim=1)
        with torch.inference_mode():
            predicted_image = generator(generator_input)
            inpainted = binary_mask * predicted_image + (1 - binary_mask) * image_tensor
        height, width = image_array.shape[:2]
        cases.append(
            {
                "name": name,
                "image": torch.from_numpy(np.asarray(image_array).copy()),
                "mask": torch.from_numpy(np.asarray(mask_array).copy()),
                "pixel_values": torch.from_numpy(image.copy()),
                "binary_mask": torch.from_numpy(mask.copy()),
                "completed": inpainted[0, :, :height, :width].cpu(),
            }
        )

    metadata = {
        "source_revision": args.source_revision,
        "config_sha256": sha256(config_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "device_type": device.type,
        "torch_version": torch.__version__,
        "case_count": len(cases),
        "comparison": "bitwise tensor equality on the same device",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"metadata": metadata, "cases": cases}, args.output)
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
