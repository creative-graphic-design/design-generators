"""Record the exact objective and input stream used by production LACE updates."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import runpy
import statistics
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping
from types import FrameType
from typing import Iterator, TypedDict, cast
from unittest.mock import patch

import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_UPDATES = 1500
LOADER_SEED = 42975
OBSERVATIONS: dict[str, object] = {}
BatchLoader = DataLoader[object]


class UpdateRecord(TypedDict):
    step: int
    batch_ids: list[str]
    objective: float


sys.modules.setdefault("production_loss_comparison", sys.modules[__name__])


def _rng_digest() -> str:
    digest = hashlib.sha256(torch.get_rng_state().numpy().tobytes())
    if torch.cuda.is_available():
        for value in torch.cuda.get_rng_state_all():
            digest.update(value.cpu().numpy().tobytes())
    return digest.hexdigest()


def _state_sha256(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(
            name.encode()
            + b"\0"
            + str(tensor.dtype).encode()
            + b"\0"
            + repr(tuple(tensor.shape)).encode()
            + b"\0"
        )
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _training_config(dataset: str) -> dict[str, object]:
    path = ROOT / "models" / "lace" / "configs" / "training" / f"lace_{dataset}.yaml"
    config = yaml.safe_load(path.read_text())
    return cast(dict[str, object], config["model"]["init_args"])


def _original_training_arguments(dataset: str) -> list[str]:
    config = _training_config(dataset)
    return [
        "--nepoch",
        "50",
        "--dataset",
        dataset,
        "--data_dir",
        ".cache/lace/data",
        "--device",
        "cuda",
        "--no-enable_test",
        "--dim_transformer",
        str(config["dim_transformer"]),
    ]


def _model_recipe(model: torch.nn.Module) -> dict[str, int]:
    encoder = getattr(model, "model", model)
    input_layer = cast(torch.nn.Linear, getattr(encoder, "layer_in"))
    layers = cast(torch.nn.ModuleList, getattr(encoder, "layers"))
    first_layer = layers[0]
    attention = cast(torch.nn.MultiheadAttention, getattr(first_layer, "self_attn"))
    feedforward = cast(torch.nn.Linear, getattr(first_layer, "linear1"))
    return {
        "seq_dim": input_layer.in_features,
        "dim_transformer": input_layer.out_features,
        "num_layers": len(layers),
        "nhead": attention.num_heads,
        "feature_dim": feedforward.out_features,
    }


def _loader_recipe(loader: BatchLoader) -> dict[str, int | bool | None]:
    return {
        "batch_size": loader.batch_size,
        "num_workers": loader.num_workers,
        "pin_memory": loader.pin_memory,
    }


def _optimizer_recipe(optimizer: torch.optim.Optimizer) -> dict[str, object]:
    group = optimizer.param_groups[0]
    return {
        "class": f"{type(optimizer).__module__}.{type(optimizer).__qualname__}",
        "lr": group["lr"],
        "betas": list(group["betas"]),
        "eps": group["eps"],
        "weight_decay": group["weight_decay"],
        "amsgrad": group["amsgrad"],
    }


def _resolved_recipe() -> dict[str, object]:
    required = ("model_recipe", "loader_recipe", "optimizer_recipe")
    missing = [key for key in required if key not in OBSERVATIONS]
    if missing:
        raise RuntimeError(f"missing measured training recipe values: {missing}")

    return {
        "model": OBSERVATIONS["model_recipe"],
        "loader": OBSERVATIONS["loader_recipe"],
        "optimizer": OBSERVATIONS["optimizer_recipe"],
    }


def _git_commit(path: Path) -> str:
    command = ["git", "-C", str(path), "rev-parse", "HEAD"]
    return subprocess.check_output(command, text=True).strip()


def _batch_ids(batch: object) -> list[str]:
    ids = batch.get("id") if isinstance(batch, Mapping) else None
    if not isinstance(ids, list) or not all(isinstance(value, str) for value in ids):
        raise TypeError("LACE training batches must carry string sample IDs")
    return cast(list[str], ids)


def _write_summary(
    output_root: Path,
    system: str,
    seed: int,
    dataset: str,
    updates: list[UpdateRecord],
    initial_state_sha256: str,
    command: list[str],
) -> None:
    trace_path = output_root / "updates.jsonl"
    batches = json.dumps([item["batch_ids"] for item in updates], separators=(",", ":"))
    summary = dict(
        system=system,
        training_seed=seed,
        dataset=dataset,
        loader_seed=LOADER_SEED,
        optimizer_updates=len(updates),
        source_commit=_git_commit(ROOT),
        vendor_commit=_git_commit(ROOT / "vendor" / "lace"),
        entrypoint_command=command,
        resolved_recipe=_resolved_recipe(),
        initialization="own model/Adam init; no state copied",
        objective="exact train_loss = diffusion + constraint + reconstruct; per-batch postfix, unsmoothed",
        seed_observations=OBSERVATIONS,
        initial_model_state_sha256=initial_state_sha256,
        batch_sequence_sha256=hashlib.sha256(batches.encode()).hexdigest(),
        updates_path=str(trace_path.relative_to(ROOT)),
        updates_sha256=_sha256(trace_path),
        per_seed_objective_median=statistics.median(
            item["objective"] for item in updates
        ),
    )
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )


class _RecordedLoader:
    def __init__(
        self, loader: BatchLoader, seed: int, state: dict[str, object]
    ) -> None:
        self.loader = loader
        self.seed = seed
        self.state = state
        generator = torch.Generator().manual_seed(LOADER_SEED)
        setattr(self.loader, "generator", generator)
        sampler = getattr(self.loader, "sampler")
        if hasattr(sampler, "generator"):
            setattr(sampler, "generator", generator)

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self) -> Iterator[object]:
        for index, batch in enumerate(self.loader):
            attr = getattr(batch, "attr", {})
            ids = attr.get("name", []) if isinstance(attr, Mapping) else []
            self.state["batch_ids"] = _batch_ids({"id": ids})
            if index == 0 and not self.state.get("global_seeded"):
                torch.manual_seed(self.seed)
                self.state["global_seeded"] = True
            yield batch


def run_original(seed: int, output_root: Path, dataset: str) -> None:
    sys.path.insert(0, str(ROOT / "vendor" / "lace"))
    output_root.mkdir(parents=True, exist_ok=True)
    updates: list[UpdateRecord] = []
    state: dict[str, object] = {"batch_ids": []}
    stream = (output_root / "updates.jsonl").open("w")
    train_path = ROOT / "vendor" / "lace" / "train.py"
    source_lines = train_path.read_text().splitlines()
    loss_line = next(
        i for i, line in enumerate(source_lines, 1) if line.strip() == "loss.backward()"
    )
    data_module = importlib.import_module("util.datasets.load_data")
    original_init_dataset = cast(
        Callable[..., tuple[object, BatchLoader]], getattr(data_module, "init_dataset")
    )

    def initialize_dataset(*args: object, **kwargs: object) -> tuple[object, object]:
        OBSERVATIONS["pre_loader_torch_rng_sha256"] = _rng_digest()
        dataset, loader = original_init_dataset(*args, **kwargs)
        if kwargs.get("split") == "train":
            OBSERVATIONS["loader_recipe"] = _loader_recipe(loader)
            return dataset, _RecordedLoader(loader, seed, state)

        return dataset, loader

    setattr(data_module, "init_dataset", initialize_dataset)
    diffusion_module = importlib.import_module("model_diffusion")
    original_diffusion_init = diffusion_module.Diffusion.__init__
    initial_state_sha256 = ""

    def seeded_diffusion_init(self: object, *args: object, **kwargs: object) -> None:
        nonlocal initial_state_sha256
        OBSERVATIONS["pre_model_torch_rng_sha256"] = _rng_digest()
        torch.manual_seed(seed)
        original_diffusion_init(self, *args, **kwargs)
        model = cast(torch.nn.Module, getattr(self, "model"))
        OBSERVATIONS["model_recipe"] = _model_recipe(model)
        initial_state_sha256 = _state_sha256(model.state_dict())

    diffusion_module.Diffusion.__init__ = seeded_diffusion_init
    ema_module = importlib.import_module("util.ema")
    original_ema_update = ema_module.EMA.update
    optimizer_module = importlib.import_module("torch.optim")
    original_adam = optimizer_module.Adam

    def observed_adam(
        params: Iterable[torch.Tensor],
        lr: float,
        *,
        weight_decay: float,
        betas: tuple[float, float],
        amsgrad: bool,
        eps: float,
    ) -> torch.optim.Optimizer:
        optimizer = original_adam(
            params,
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            amsgrad=amsgrad,
            eps=eps,
        )
        OBSERVATIONS["optimizer_recipe"] = _optimizer_recipe(optimizer)
        return optimizer

    class UpdatesComplete(Exception):
        pass

    def stop_after_update(self: object, model: object) -> object:
        result = original_ema_update(self, model)
        if len(updates) == DEFAULT_UPDATES:
            raise UpdatesComplete
        return result

    ema_module.EMA.update = stop_after_update

    def local_trace(frame: FrameType, event: str, arg: object) -> object:
        if event == "line" and frame.f_lineno == loss_line:
            loss = cast(torch.Tensor, frame.f_locals["loss"])
            record: UpdateRecord = {
                "step": len(updates) + 1,
                "batch_ids": cast(list[str], state["batch_ids"]),
                "objective": float(loss.detach().item()),
            }
            updates.append(record)
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
            stream.flush()
        return local_trace

    resolved = train_path.resolve()
    sys.argv = [str(train_path), *_original_training_arguments(dataset)]

    def global_trace(frame: FrameType, event: str, arg: object) -> object:
        if event == "call" and Path(frame.f_code.co_filename).resolve() == resolved:
            return local_trace
        return None

    sys.settrace(global_trace)
    try:
        with patch.object(optimizer_module, "Adam", new=observed_adam):
            runpy.run_path(str(train_path), run_name="__main__")
    except UpdatesComplete:
        pass
    finally:
        sys.settrace(None)
        stream.close()
    if len(updates) != DEFAULT_UPDATES:
        raise RuntimeError(f"expected {DEFAULT_UPDATES} updates, got {len(updates)}")
    OBSERVATIONS["first_loader_sample_ids"] = updates[0]["batch_ids"]
    _write_summary(
        output_root, "original", seed, dataset, updates, initial_state_sha256, sys.argv
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("original",), required=True)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument(
        "--dataset", choices=("publaynet", "rico25"), default="publaynet"
    )
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run_original(args.seed, args.output_root, args.dataset)


if __name__ == "__main__":
    main()
