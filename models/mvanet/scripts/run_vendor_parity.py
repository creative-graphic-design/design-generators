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
from typing import Final, Literal, ParamSpec, TypedDict, TypeVar, cast
from unittest.mock import patch

import torch
import torch.nn.functional as F
from jaxtyping import Float, Shaped
from mvanet import MVANetImageProcessor, MVANetModel, MVANetPipeline
from PIL import Image
from torchvision.transforms import functional as tvf

MAX_MASK_ERROR: Final[float] = 1e-4
MIN_BINARY_AGREEMENT: Final[float] = 0.9999
SOURCE_REVISION: Final[str] = "edecec5db30c1c40d5204c630ec3779a428795ee"
P = ParamSpec("P")
R = TypeVar("R")


class MaskComparison(TypedDict):
    """Error and binary agreement for one sigmoid mask comparison."""

    max_absolute_error: float
    binary_pixel_agreement: float
    passed: bool


class PreprocessingComparison(TypedDict):
    """Exact equality result for a source/package input tensor pair."""

    exact: bool
    max_absolute_error: float
    passed: bool


class SerializedComparison(TypedDict):
    """Pixel differences for masks returned by the public image pipeline."""

    exact: bool
    differing_pixels: int
    max_absolute_error: float


class CaseResult(TypedDict):
    """Parity result for one RGB input case."""

    name: str
    input_size_width_height: list[int]
    input_sha256: str
    checkpoint_sha256: str
    device: str
    framework: dict[str, str]
    same_tensor: MaskComparison
    preprocessing: PreprocessingComparison
    end_to_end: MaskComparison
    serialized_output: SerializedComparison
    passed: bool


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
) -> MaskComparison:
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


def make_image(
    case: str, natural_image: Path | None
) -> tuple[Image.Image, Shaped[torch.Tensor, "3 height width"]]:
    """Create the pinned synthetic input or load the supplied natural image."""
    if case == "natural_forest_original":
        if natural_image is None:
            raise ValueError("--natural-image is required for the natural image case")

        image = Image.open(natural_image).convert("RGB")
        pixels = tvf.pil_to_tensor(image)
        return image, pixels

    size = {
        "synthetic_square_1024": (1024, 1024),
        "synthetic_nonsquare_517x381": (517, 381),
    }[case]
    width, height = size
    generator = torch.Generator(device="cpu").manual_seed(1729)
    pixels = torch.randint(
        0, 256, (3, height, width), dtype=torch.uint8, generator=generator
    )
    return tvf.to_pil_image(pixels), pixels


def source_prediction(
    network: torch.nn.Module,
    values: Float[torch.Tensor, "1 3 height width"],
    original_size: tuple[int, int],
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
                    size = (
                        int(values.shape[-2] * scale),
                        int(values.shape[-1] * scale),
                    )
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
                original_size, Image.Resampling.BILINEAR
            )
        )
        restored_image = tvf.to_tensor(
            tvf.to_pil_image(probability).resize(
                original_size, Image.Resampling.BILINEAR
            )
        )
        return restored_float, restored_image


def main() -> None:
    """Run the planned multi-image parity comparisons on CPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Path to the released checkpoint"
    )
    parser.add_argument(
        "--vendor-root",
        type=Path,
        required=True,
        help="Path to the pinned MVANet source",
    )
    parser.add_argument(
        "--model-path", type=Path, required=True, help="Converted model directory"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Path for the combined parity JSON"
    )
    parser.add_argument(
        "--natural-image",
        type=Path,
        help="Path to the CC0 forest image; required when --case includes the natural image",
    )
    parser.add_argument(
        "--case",
        choices=(
            "all",
            "synthetic_square_1024",
            "synthetic_nonsquare_517x381",
            "natural_forest_original",
        ),
        default="all",
        help="Input case to compare (default: all three planned cases)",
    )
    parser.add_argument(
        "--phase",
        choices=("all", "reference", "candidate", "compare"),
        default="all",
        help="Comparison stage (default: run all stages)",
    )
    args = parser.parse_args()

    if torch.cuda.is_available():
        raise RuntimeError("Run MVANet parity on a CPU Colab runtime")

    if args.case in ("all", "natural_forest_original") and args.natural_image is None:
        parser.error("--natural-image is required for the planned input matrix")

    if args.phase == "all":
        cases = (
            (
                "synthetic_square_1024",
                "synthetic_nonsquare_517x381",
                "natural_forest_original",
            )
            if args.case == "all"
            else (args.case,)
        )
        for case in cases:
            for phase in ("reference", "candidate", "compare"):
                command = [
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
                    "--case",
                    case,
                    "--phase",
                    phase,
                ]
                if args.natural_image is not None:
                    command.extend(("--natural-image", str(args.natural_image)))

                subprocess.run(command, check=True)

        case_results: list[CaseResult] = [
            cast(
                CaseResult, json.loads(case_output_path(args.output, case).read_text())
            )
            for case in cases
        ]
        same_tensor = aggregate_mask_comparison(case_results, "same_tensor")
        end_to_end = aggregate_mask_comparison(case_results, "end_to_end")
        preprocessing = {
            "exact": all(case["preprocessing"]["exact"] for case in case_results),
            "max_absolute_error": max(
                case["preprocessing"]["max_absolute_error"] for case in case_results
            ),
            "passed": all(case["preprocessing"]["passed"] for case in case_results),
        }
        serialized_output = {
            "exact": all(case["serialized_output"]["exact"] for case in case_results),
            "max_absolute_error": max(
                case["serialized_output"]["max_absolute_error"] for case in case_results
            ),
            "differing_pixels": sum(
                case["serialized_output"]["differing_pixels"] for case in case_results
            ),
        }
        results = {
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "device": "cpu",
            "framework": {"torch": torch.__version__},
            "source_revision": SOURCE_REVISION,
            "criteria": {
                "max_mask_error": MAX_MASK_ERROR,
                "minimum_binary_agreement": MIN_BINARY_AGREEMENT,
                "preprocessing": "exact tensor equality",
            },
            "cases": case_results,
            "same_tensor": same_tensor,
            "preprocessing": preprocessing,
            "end_to_end": end_to_end,
            "serialized_output": serialized_output,
            "passed": (
                same_tensor["passed"]
                and preprocessing["passed"]
                and end_to_end["passed"]
            ),
        }
        if args.natural_image is not None:
            results["natural_image_sha256"] = sha256_file(args.natural_image)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
        print(json.dumps(results, indent=2, sort_keys=True))
        if not results["passed"]:
            raise SystemExit(1)

        return

    if args.case == "all":
        parser.error("phase-specific runs require one --case")

    torch.manual_seed(1729)
    torch.set_num_threads(1)
    image, pixels = make_image(args.case, args.natural_image)
    phase_path = args.output.with_name(
        f"{args.output.stem}.{args.case}.{args.phase}.pt"
    )
    case_output = case_output_path(args.output, args.case)
    input_sha256 = hashlib.sha256(pixels.numpy().tobytes()).hexdigest()

    if args.phase == "reference":
        source_input = source_preprocess(image)
        package_input = MVANetImageProcessor()(image, return_tensors="pt")[
            "pixel_values"
        ]
        source = cpu_reference_model(args.vendor_root, args.checkpoint)
        with cpu_device_context(), torch.inference_mode():
            reference_same_tensor = source(package_input).sigmoid()
        print("source same-tensor inference complete", flush=True)
        source_end_to_end, source_saved_image = source_prediction(
            source, source_input, image.size
        )
        torch.save(
            {
                "same_tensor": reference_same_tensor,
                "preprocessing": source_input,
                "end_to_end": source_end_to_end,
                "saved_image": source_saved_image,
                "input_sha256": input_sha256,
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
        args.output.with_name(f"{args.output.stem}.{args.case}.reference.pt"),
        map_location="cpu",
        weights_only=True,
    )
    candidate = torch.load(
        args.output.with_name(f"{args.output.stem}.{args.case}.candidate.pt"),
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
    serialized_difference = (reference["saved_image"] - candidate["saved_image"]).abs()
    results = {
        "name": args.case,
        "input_size_width_height": list(image.size),
        "input_sha256": reference["input_sha256"],
        "checkpoint_sha256": sha256_file(args.checkpoint),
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
            "max_absolute_error": float(serialized_difference.max()),
        },
        "passed": same_tensor["passed"]
        and preprocessing["passed"]
        and end_to_end["passed"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    case_output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    phase_path.unlink(missing_ok=True)
    args.output.with_name(f"{args.output.stem}.{args.case}.reference.pt").unlink(
        missing_ok=True
    )
    args.output.with_name(f"{args.output.stem}.{args.case}.candidate.pt").unlink(
        missing_ok=True
    )
    print(json.dumps(results, indent=2, sort_keys=True))
    if not results["passed"]:
        raise SystemExit(1)


def case_output_path(output: Path, case: str) -> Path:
    """Return the per-case JSON result path for the requested output stem."""
    return output.with_name(f"{output.stem}.{case}.json")


def aggregate_mask_comparison(
    cases: list[CaseResult], key: Literal["same_tensor", "end_to_end"]
) -> MaskComparison:
    """Aggregate worst-case mask error and binary agreement across inputs."""
    comparisons = [case[key] for case in cases]
    maximum_error = max(case["max_absolute_error"] for case in comparisons)
    binary_agreement = min(case["binary_pixel_agreement"] for case in comparisons)
    return {
        "max_absolute_error": maximum_error,
        "binary_pixel_agreement": binary_agreement,
        "passed": all(case["passed"] for case in comparisons),
    }


if __name__ == "__main__":
    main()
