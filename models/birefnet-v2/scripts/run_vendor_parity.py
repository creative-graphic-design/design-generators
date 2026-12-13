"""Compare the converted model with the pinned original inference implementation."""

from __future__ import annotations

import argparse
import hashlib
import gc
import os
import importlib
import json
import platform
import subprocess
import sys
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F
import timm
import transformers
from birefnet_v2 import BiRefNetV2ImageProcessor, BiRefNetV2Model
from birefnet_v2.conversion import get_checkpoint
from jaxtyping import Float, Shaped
from PIL import Image
from torchvision import transforms

SOURCE_REVISION = "48156c6d3e6966f61755604aa681a423e2e68d49"
MAX_MASK_ERROR = 1e-4
MIN_BINARY_AGREEMENT = 0.9999
VendorRevisionReader = Callable[[Path], tuple[str, bool]]


def run_sequential_predictions(
    reference_factory: Callable[[], torch.nn.Module],
    candidate_factory: Callable[[], torch.nn.Module],
    inputs: Sequence[
        tuple[
            Path,
            Float[torch.Tensor, "1 3 height width"],
            Float[torch.Tensor, "1 3 height width"],
            float,
        ]
    ],
    reference_predict: Callable[
        [torch.nn.Module, Float[torch.Tensor, "1 3 height width"]],
        Float[torch.Tensor, "1 1 height width"],
    ],
    candidate_predict: Callable[
        [torch.nn.Module, Float[torch.Tensor, "1 3 height width"]],
        Float[torch.Tensor, "1 1 height width"],
    ],
) -> list[dict[str, float | bool | str]]:
    """Run each model separately and retain only CPU predictions and metadata."""
    reference_model = reference_factory()
    reference_outputs = [
        reference_predict(reference_model, reference_input).detach().float().cpu()
        for _, reference_input, _, _ in inputs
    ]
    del reference_model
    gc.collect()

    candidate_model = candidate_factory()
    results: list[dict[str, float | bool | str]] = []
    for (path, reference_input, candidate_input, input_error), reference_output in zip(
        inputs, reference_outputs, strict=True
    ):
        candidate_output = (
            candidate_predict(candidate_model, candidate_input).detach().float().cpu()
        )
        result = compare(reference_output, candidate_output)
        results.append(
            {
                "input": path.name,
                "input_sha256": sha256(path),
                "preprocess_max_absolute_error": input_error,
                "preprocess_exact": input_error == 0.0,
                **result,
            }
        )

    del candidate_model
    gc.collect()
    return results


def read_vendor_revision(vendor_root: Path) -> tuple[str, bool]:
    """Read the checkout revision and whether tracked files differ from it."""
    revision_result = subprocess.run(
        ["git", "-C", str(vendor_root), "rev-parse", "HEAD"],
        capture_output=True,
        check=False,
        text=True,
    )
    revision = revision_result.stdout.strip()
    if revision_result.returncode != 0 or not revision:
        detail = revision_result.stderr.strip() or "git returned no revision"
        raise RuntimeError(detail)

    dirty_result = subprocess.run(
        ["git", "-C", str(vendor_root), "diff", "--quiet", "HEAD", "--"],
        capture_output=True,
        check=False,
        text=True,
    )
    if dirty_result.returncode not in (0, 1):
        detail = dirty_result.stderr.strip() or "git could not inspect tracked files"
        raise RuntimeError(detail)

    return revision, dirty_result.returncode == 1


def validate_vendor_revision(
    vendor_root: Path,
    revision_reader: VendorRevisionReader = read_vendor_revision,
) -> str:
    """Require the reference checkout to match the pinned, clean source tree."""
    try:
        actual_revision, is_dirty = revision_reader(vendor_root)
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(
            f"Could not verify reference revision: expected {SOURCE_REVISION}, "
            f"actual unknown ({error})"
        ) from error

    if is_dirty:
        raise ValueError(
            f"Reference revision mismatch: expected {SOURCE_REVISION}, "
            f"actual {actual_revision} (tracked files are dirty)"
        )

    if actual_revision != SOURCE_REVISION:
        raise ValueError(
            f"Reference revision mismatch: expected {SOURCE_REVISION}, "
            f"actual {actual_revision}"
        )

    return actual_revision


def sha256(path: Path) -> str:
    """Return a file digest for parity-result provenance."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cpu_model() -> str:
    """Return the Linux CPU model name when the runtime exposes it."""
    cpu_info = Path(os.sep, "proc", "cpuinfo")
    if cpu_info.is_file():
        for line in cpu_info.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()

    return platform.processor() or "unknown"


def reference_state_dict(
    source: dict[str, Shaped[torch.Tensor, "..."]],
) -> dict[str, Shaped[torch.Tensor, "..."]]:
    """Strip training wrappers before strict loading into the original model."""
    normalized: dict[str, Shaped[torch.Tensor, "..."]] = {}
    for key, value in source.items():
        normalized_key = key
        for prefix in ("module.", "_orig_mod."):
            if normalized_key.startswith(prefix):
                normalized_key = normalized_key[len(prefix) :]

        if normalized_key in normalized:
            raise ValueError(f"Reference checkpoint key collision: {normalized_key}")

        normalized[normalized_key] = value

    return normalized


def reference_tensor(
    image_path: Path, size: tuple[int, int]
) -> Float[torch.Tensor, "1 3 height width"]:
    """Use the pinned inference preprocessing operations directly."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not decode input image: {image_path}")
    image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    return transform(Image.fromarray(image)).unsqueeze(0)


def compare(
    reference: Float[torch.Tensor, "batch 1 height width"],
    candidate: Float[torch.Tensor, "batch 1 height width"],
) -> dict[str, float | bool]:
    """Compare probability maps under the accepted mask error criteria."""
    difference = (reference - candidate).abs()
    agreement = (reference >= 0.5) == (candidate >= 0.5)
    maximum = float(difference.max())
    binary = float(agreement.float().mean())
    return {
        "max_absolute_error": maximum,
        "binary_pixel_agreement": binary,
        "passed": maximum <= MAX_MASK_ERROR and binary >= MIN_BINARY_AGREEMENT,
    }


def main() -> None:
    """Load original and converted models and compare fixed image inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vendor", type=Path, required=True)
    parser.add_argument("--checkpoint-name", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--converted", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    checkpoint = get_checkpoint(args.checkpoint_name)
    try:
        source_revision = validate_vendor_revision(args.vendor)
    except ValueError as error:
        parser.error(str(error))

    if args.device == "cpu":
        # A fixed single-thread deterministic path stabilizes CPU parity comparisons.
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    sys.path.insert(0, str(args.vendor))
    config_module = importlib.import_module("configs.config")
    reference_module = importlib.import_module("models.birefnet_v2.birefnet_v2")
    config = config_module.config
    config.bb = checkpoint.reference_backbone
    config.lateral_channels_in_collection = [checkpoint.backbone_channels] * 4
    processor = BiRefNetV2ImageProcessor.from_pretrained(args.converted)
    height, width = config.size[1], config.size[0]
    prepared_inputs: list[
        tuple[
            Path,
            Float[torch.Tensor, "1 3 height width"],
            Float[torch.Tensor, "1 3 height width"],
            float,
        ]
    ] = []
    for path in args.inputs:
        source_tensor = reference_tensor(path, (config.size[0], config.size[1])).to(
            args.device
        )
        candidate_tensor = processor(
            Image.open(path).convert("RGB"), return_tensors="pt"
        ).pixel_values.to(args.device)
        input_error = float((source_tensor - candidate_tensor).abs().max())
        prepared_inputs.append((path, source_tensor, candidate_tensor, input_error))

    is_cuda = str(args.device).startswith("cuda")
    capability = torch.cuda.get_device_capability(args.device) if is_cuda else (0, 0)
    use_bfloat16 = is_cuda and capability[0] >= 8
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bfloat16
        else nullcontext()
    )

    def reference_predict(
        model: torch.nn.Module, tensor: Float[torch.Tensor, "1 3 height width"]
    ) -> Float[torch.Tensor, "1 1 height width"]:
        with torch.inference_mode(), autocast:
            logits = model(tensor)[-1]
        mask = logits.float().sigmoid()
        if mask.shape[-2:] != (height, width):
            mask = F.interpolate(
                mask, size=(height, width), mode="bilinear", align_corners=True
            )
        return mask

    def candidate_predict(
        model: torch.nn.Module, tensor: Float[torch.Tensor, "1 3 height width"]
    ) -> Float[torch.Tensor, "1 1 height width"]:
        with torch.inference_mode(), autocast:
            logits = model(pixel_values=tensor).logits
        return logits.float().sigmoid()

    def reference_factory() -> torch.nn.Module:
        source_state = torch.load(
            args.checkpoint, map_location="cpu", weights_only=True
        )
        state = reference_state_dict(source_state)
        del source_state
        model = reference_module.BiRefNetV2(bb_pretrained=False).to(args.device).eval()
        model.load_state_dict(state, strict=True)
        del state
        gc.collect()
        return model

    def candidate_factory() -> torch.nn.Module:
        return BiRefNetV2Model.from_pretrained(args.converted).to(args.device).eval()

    results = run_sequential_predictions(
        reference_factory,
        candidate_factory,
        prepared_inputs,
        reference_predict,
        candidate_predict,
    )
    results = [
        {"autocast_dtype": "bfloat16" if use_bfloat16 else "none", **case}
        for case in results
    ]

    report = {
        "source_revision": source_revision,
        "checkpoint_name": checkpoint.name,
        "checkpoint_sha256": sha256(args.checkpoint),
        "device": args.device,
        "environment": {
            "cpu_model": cpu_model(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "timm": timm.__version__,
        },
        "criteria": {
            "max_absolute_error": MAX_MASK_ERROR,
            "min_binary_pixel_agreement": MIN_BINARY_AGREEMENT,
        },
        "cases": results,
        "passed": len(results) >= 3
        and all(case["passed"] and case["preprocess_exact"] for case in results),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
