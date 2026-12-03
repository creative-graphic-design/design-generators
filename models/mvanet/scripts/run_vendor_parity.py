"""Compare converted MVANet inference with the pinned source implementation."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
import types
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Final, ParamSpec, TypeVar, cast
from unittest.mock import patch

import torch
import torch.nn.functional as F
from jaxtyping import Float, Shaped
from mvanet import MVANetImageProcessor, MVANetModel, MVANetPipeline
from PIL import Image
from torchvision.transforms import functional as tvf

MAX_MASK_ERROR: Final[float] = 1e-4
MIN_BINARY_AGREEMENT: Final[float] = 0.9999
P = ParamSpec("P")
R = TypeVar("R")


def sha256_file(path: Path) -> str:
    """Return a file's SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def compare_masks(
    reference: Shaped[torch.Tensor, ...],
    candidate: Shaped[torch.Tensor, ...],
) -> dict[str, float | bool]:
    """Measure sigmoid-mask error and agreement after binary thresholding."""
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


@contextmanager
def cpu_device_context() -> Iterator[None]:
    """Patch device-only CUDA calls in the source inference implementation."""
    original_arange = torch.arange
    original_zeros = torch.zeros

    def cpu_device(function: Callable[P, R]) -> Callable[P, R]:
        def call(*args: P.args, **kwargs: P.kwargs) -> R:
            if kwargs.get("device") == "cuda":
                cpu_kwargs = cast(P.kwargs, {**kwargs, "device": "cpu"})
                return function(*args, **cpu_kwargs)

            return function(*args, **kwargs)

        return call

    with ExitStack() as stack:
        stack.enter_context(patch.object(torch, "arange", cpu_device(original_arange)))
        stack.enter_context(patch.object(torch, "zeros", cpu_device(original_zeros)))
        stack.enter_context(
            patch.object(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
        )
        yield


def cpu_reference_model(vendor_root: Path, checkpoint: Path) -> torch.nn.Module:
    """Load the pinned source inference model on CPU."""
    mmdet_utils = types.ModuleType("mmdet.utils")
    mmdet_utils.__dict__["get_root_logger"] = lambda: logging.getLogger(
        "mvanet-reference"
    )
    mmdet = types.ModuleType("mmdet")
    mmdet.__dict__["utils"] = mmdet_utils
    sys.modules["mmdet"] = mmdet
    sys.modules["mmdet.utils"] = mmdet_utils
    sys.path.insert(0, str(vendor_root.resolve()))
    from model.MVANet import inf_MVANet

    with cpu_device_context():
        network = inf_MVANet().eval()

    source_state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    current_state = network.state_dict()
    selected = {
        key: value for key, value in source_state.items() if key in current_state
    }
    if not selected:
        raise RuntimeError(
            "The checkpoint has no keys matching the source inference model"
        )
    current_state.update(selected)
    network.load_state_dict(current_state)
    return network


def source_preprocess(
    image: Image.Image,
) -> Float[torch.Tensor, "1 3 height width"]:
    """Apply the official PIL resize and torchvision normalization operations."""
    resized = image.convert("RGB").resize((1024, 1024), Image.Resampling.BILINEAR)
    return tvf.normalize(
        tvf.to_tensor(resized),
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
    ).unsqueeze(0)


def source_prediction(
    network: torch.nn.Module,
    values: Float[torch.Tensor, "1 3 height width"],
) -> tuple[
    Shaped[torch.Tensor, "1 height width"],
    Shaped[torch.Tensor, "1 height width"],
]:
    """Return the restored float mask and saved 8-bit source mask."""
    predictions = []
    with cpu_device_context(), torch.inference_mode():
        for flip in (False, True):
            for scale in (0.75, 1.0, 1.125):
                augmented = values.flip(-1) if flip else values
                if scale != 1.0:
                    size = (int(1024 * scale), int(1024 * scale))
                    augmented = F.interpolate(
                        augmented, size=size, mode="bilinear", align_corners=False
                    )
                logits = network(augmented)
                if scale != 1.0:
                    size = (
                        int(logits.shape[-2] / scale),
                        int(logits.shape[-1] / scale),
                    )
                    logits = F.interpolate(
                        logits, size=size, mode="bilinear", align_corners=False
                    )
                predictions.append(logits.flip(-1) if flip else logits)

        probability = torch.stack(predictions).mean(0).sigmoid()[0]
        restored_float = tvf.pil_to_tensor(
            tvf.to_pil_image(probability, mode="F").resize(
                (517, 381), Image.Resampling.BILINEAR
            )
        )
        restored_image = tvf.to_tensor(
            tvf.to_pil_image(probability).resize((517, 381), Image.Resampling.BILINEAR)
        )
        return restored_float, restored_image


def main() -> None:
    """Run all three parity comparisons on CPU and save their evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--vendor-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--phase", choices=("all", "reference", "candidate", "compare"), default="all"
    )
    args = parser.parse_args()

    if torch.cuda.is_available():
        raise RuntimeError("Run MVANet parity on a CPU Colab runtime")

    if args.phase == "all":
        for phase in ("reference", "candidate", "compare"):
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--checkpoint",
                    str(args.checkpoint),
                    "--vendor-root",
                    str(args.vendor_root),
                    "--model-path",
                    str(args.model_path),
                    "--output",
                    str(args.output),
                    "--phase",
                    phase,
                ],
                check=True,
            )

        return

    torch.manual_seed(1729)
    torch.set_num_threads(1)
    pixels = torch.randint(0, 256, (3, 381, 517), dtype=torch.uint8)
    image = tvf.to_pil_image(pixels)
    phase_path = args.output.with_name(f"{args.output.stem}.{args.phase}.pt")

    if args.phase == "reference":
        source_input = source_preprocess(image)
        package_input = MVANetImageProcessor()(image, return_tensors="pt")[
            "pixel_values"
        ]
        source = cpu_reference_model(args.vendor_root, args.checkpoint)
        with cpu_device_context(), torch.inference_mode():
            reference_same_tensor = source(package_input).sigmoid()
        print("source same-tensor inference complete", flush=True)
        source_end_to_end, source_saved_image = source_prediction(source, source_input)
        torch.save(
            {
                "same_tensor": reference_same_tensor,
                "preprocessing": source_input,
                "end_to_end": source_end_to_end,
                "saved_image": source_saved_image,
                "input_sha256": hashlib.sha256(pixels.numpy().tobytes()).hexdigest(),
            },
            phase_path,
        )
        print("source end-to-end inference complete", flush=True)

        return

    if args.phase == "candidate":
        package_input = MVANetImageProcessor()(image, return_tensors="pt")[
            "pixel_values"
        ]
        package = MVANetModel.from_pretrained(
            args.model_path, local_files_only=True
        ).eval()
        print("package checkpoint loaded", flush=True)
        with torch.inference_mode():
            candidate_same_tensor = package(pixel_values=package_input).logits.sigmoid()
        print("package same-tensor inference complete", flush=True)
        pipeline = MVANetPipeline(
            model=package,
            image_processor=MVANetImageProcessor(),
            device=torch.device("cpu"),
        )
        with torch.inference_mode():
            package_output = pipeline._forward(pipeline.preprocess(image))
        candidate_probability = cast(
            Shaped[torch.Tensor, "1 1 height width"], package_output["mask"]
        )[0]
        candidate_end_to_end = tvf.pil_to_tensor(
            tvf.to_pil_image(candidate_probability, mode="F").resize(
                image.size, Image.Resampling.BILINEAR
            )
        )
        candidate_saved_image = pipeline.postprocess(package_output)["mask"].unsqueeze(
            0
        )
        torch.save(
            {
                "same_tensor": candidate_same_tensor,
                "preprocessing": package_input,
                "end_to_end": candidate_end_to_end,
                "saved_image": candidate_saved_image,
            },
            phase_path,
        )
        print("package end-to-end inference complete", flush=True)

        return

    reference = torch.load(
        args.output.with_name(f"{args.output.stem}.reference.pt"),
        map_location="cpu",
        weights_only=True,
    )
    candidate = torch.load(
        args.output.with_name(f"{args.output.stem}.candidate.pt"),
        map_location="cpu",
        weights_only=True,
    )
    preprocessing_difference = (
        reference["preprocessing"] - candidate["preprocessing"]
    ).abs()
    same_tensor = compare_masks(reference["same_tensor"], candidate["same_tensor"])
    preprocessing = {
        "max_absolute_error": float(preprocessing_difference.max()),
        "exact": torch.equal(reference["preprocessing"], candidate["preprocessing"]),
        "passed": torch.equal(reference["preprocessing"], candidate["preprocessing"]),
    }
    end_to_end = compare_masks(reference["end_to_end"], candidate["end_to_end"])
    results = {
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "input_sha256": reference["input_sha256"],
        "device": "cpu",
        "framework": {"torch": torch.__version__},
        "same_tensor": same_tensor,
        "preprocessing": preprocessing,
        "end_to_end": end_to_end,
        "serialized_output": {
            "exact": torch.equal(reference["saved_image"], candidate["saved_image"]),
            "differing_pixels": int(
                (reference["saved_image"] != candidate["saved_image"]).sum()
            ),
        },
    }
    results["passed"] = (
        same_tensor["passed"] and preprocessing["passed"] and end_to_end["passed"]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    phase_path.unlink(missing_ok=True)
    args.output.with_name(f"{args.output.stem}.reference.pt").unlink(missing_ok=True)
    args.output.with_name(f"{args.output.stem}.candidate.pt").unlink(missing_ok=True)
    print(json.dumps(results, indent=2, sort_keys=True))
    if not results["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
