"""Train the original LayoutDiffusion code in one process, or convert its model.

``train`` starts the original ``scripts/train.py`` with the options given to it.
``convert`` writes a trained model in the format that the export script of this package
reads. Only the names of the weights change.
"""

from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch
from layout_diffusion.conversion import (
    load_original_state_dict,
    remap_transformer_state_dict,
)
from layout_diffusion.training.lightning_module import EMA_CHECKPOINT_KEY

ROOT = Path(__file__).resolve().parents[3]
PREPARED = ROOT / ".cache" / "layout-diffusion" / "vendor_run"


def use_one_process() -> None:
    """Stand in for ``mpi4py``, which would need an MPI library to say the same."""
    communicator = SimpleNamespace(
        rank=0,
        size=1,
        Get_rank=lambda: 0,
        Get_size=lambda: 1,
        bcast=lambda value, root=0: value,
    )
    module = ModuleType("mpi4py")
    vars(module)["MPI"] = SimpleNamespace(COMM_WORLD=communicator)
    sys.modules["mpi4py"] = module


def train(output: Path, options: list[str]) -> None:
    """Run the original training. Its log goes to ``tmp`` in the output folder."""
    use_one_process()
    code = PREPARED / "improved-diffusion"
    script = code / "scripts" / "train.py"
    sys.path.insert(0, str(code))
    # The original reads "--submit False" as true, and then takes the data folder from
    # this variable instead of --e2e_train.
    os.environ["AMLT_DATA_DIR"] = str(PREPARED)
    sys.argv = [str(script), "--checkpoint_path", str(output.resolve()), *options]
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(output)
    runpy.run_path(str(script), run_name="__main__")


def convert(checkpoint: Path, output: Path) -> None:
    """Save averaged weights (EMA) of the original under the names of this package."""
    weights = remap_transformer_state_dict(load_original_state_dict(checkpoint))
    unfinished = output.with_suffix(".unfinished")
    torch.save({EMA_CHECKPOINT_KEY: weights}, unfinished)
    unfinished.replace(output)
    print(f"converted {checkpoint.name}: {len(weights)} tensors")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    steps = parser.add_subparsers(dest="step", required=True)
    training = steps.add_parser("train", allow_abbrev=False)
    conversion = steps.add_parser("convert")
    conversion.add_argument("--checkpoint", type=Path, required=True)
    for step in (training, conversion):
        step.add_argument("--output", type=Path, required=True)

    args, options = parser.parse_known_args()
    if args.step == "train":
        train(args.output, options)
        return

    if options:
        parser.error(f"unknown options: {options}")

    convert(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
