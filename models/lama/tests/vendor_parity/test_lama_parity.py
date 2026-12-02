"""Compare the package against reference tensors generated with upstream LaMa."""

import os
from pathlib import Path

import pytest
import torch
from lama import LamaImageProcessor, LamaModel

pytestmark = pytest.mark.vendor_parity


def _missing(message: str) -> None:
    if os.environ.get("PARITY_REQUIRE") == "1":
        pytest.fail(message)
    pytest.skip(message)


def test_converted_lama_matches_original_tensors():
    reference_path = Path(".cache") / "lama" / "references" / "reference.pt"
    checkpoint_dir = Path(".cache") / "lama" / "converted" / "big-lama"
    if not reference_path.is_file():
        _missing(f"LaMa reference tensors missing: {reference_path}")
    if not checkpoint_dir.is_dir():
        _missing(f"Converted big-lama checkpoint missing: {checkpoint_dir}")
    torch.backends.cudnn.enabled = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    reference = torch.load(reference_path, map_location="cpu", weights_only=False)
    device_type = reference["metadata"].get("device_type")
    if device_type is None:
        device_type = "cpu" if reference["metadata"]["device"] == "CPU" else "cuda"
    if device_type == "cuda" and not torch.cuda.is_available():
        _missing("LaMa CUDA reference tensors require an available GPU")
    device = torch.device(device_type)
    model = (
        LamaModel.from_pretrained(checkpoint_dir, local_files_only=True)
        .to(device)
        .eval()
    )
    processor = LamaImageProcessor.from_pretrained(
        checkpoint_dir, local_files_only=True
    )
    assert len(reference["cases"]) == reference["metadata"]["case_count"]
    for case in reference["cases"]:
        batch = processor.preprocess(case["image"].numpy(), case["mask"].numpy())
        torch.testing.assert_close(
            batch["pixel_values"][0], case["pixel_values"], rtol=0, atol=0
        )
        torch.testing.assert_close(
            batch["mask"][0], case["binary_mask"], rtol=0, atol=0
        )
        pixel_values = batch["pixel_values"].to(device)
        mask = batch["mask"].to(device)
        with torch.inference_mode():
            predicted = model(
                torch.cat((pixel_values * (1 - mask), mask), dim=1)
            ).predicted_image
        assert predicted is not None
        height, width = case["image"].shape[:2]
        completed = (mask * predicted + (1 - mask) * pixel_values)[
            0, :, :height, :width
        ].cpu()
        torch.testing.assert_close(completed, case["completed"], rtol=0, atol=0)
