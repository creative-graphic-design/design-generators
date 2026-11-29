"""Run the CGL label lockstep probe and matched noise-floor phase."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TypeAlias, cast

import run_training_stages as stages
import torch
from torch import Tensor
from ralf.training.datamodule import RalfTrainingDataset

from training_reference import VendorTrainingModel, reseed, vendor_preprocess

ROOT = Path(__file__).resolve().parents[4]
# Protocol dimensions and attribution threshold: docs/training-reproduction.md:85-87.
MINIMUM_STEPS, SMOKE_STEPS, BATCH_SIZE = 300, 2, 32
LOSS_EXCEEDANCE = 1e-3
System: TypeAlias = torch.nn.Module | stages.RalfTrainingModule
Batch: TypeAlias = Mapping[str, object]
BatchFactory: TypeAlias = Callable[[int], tuple[Batch, dict[str, object]]]
LossPair: TypeAlias = Callable[[System, System, Batch, int], tuple[Tensor, Tensor]]


def _assert_tf32_disabled() -> None:
    if (
        os.environ.get("NVIDIA_TF32_OVERRIDE") != "0"
        or torch.backends.cuda.matmul.allow_tf32
        or torch.backends.cudnn.allow_tf32
    ):
        raise RuntimeError("disable NVIDIA and PyTorch TF32 before running the probe")


def _model(system: System) -> torch.nn.Module:
    return system.model if isinstance(system, stages.RalfTrainingModule) else system


def _finite(value: float, name: str, step: int) -> None:
    if not math.isfinite(value):
        raise RuntimeError(f"non-finite {name} at step {step}")


def _parameter_difference(first: System, second: System) -> float:
    first_params, second_params = (
        dict(_model(first).named_parameters()),
        dict(_model(second).named_parameters()),
    )
    if first_params.keys() != second_params.keys() or any(
        value.shape != second_params[name].shape for name, value in first_params.items()
    ):
        raise RuntimeError("systems have different parameter shapes or names")
    differences = torch.stack(
        [
            (value.detach() - second_params[name].detach()).abs().max()
            for name, value in first_params.items()
        ]
    )
    maximum = differences.max()
    if not torch.isfinite(maximum):
        raise RuntimeError("non-finite parameter or parameter difference")
    return float(maximum.item())


def _perturbed_state(model: torch.nn.Module) -> tuple[dict[str, Tensor], int]:
    names = {
        name
        for name, parameter in model.named_parameters()
        if parameter.dtype == torch.float32
    }
    if not names:
        raise RuntimeError("package copy has no float32 parameters to perturb")
    state = {
        name: value.detach().cpu().clone() for name, value in model.state_dict().items()
    }
    for name in names:
        state[name] = torch.nextafter(
            state[name], torch.full_like(state[name], math.inf)
        )
    return state, len(names)


def _optimizer(module: stages.RalfTrainingModule) -> torch.optim.Optimizer:
    return torch.optim.AdamW(module.optim_groups(), lr=1e-4, foreach=False)


def _clip(system: System, optimizer: torch.optim.Optimizer) -> None:
    if isinstance(system, stages.RalfTrainingModule):
        system.configure_gradient_clipping(optimizer)
    else:
        torch.nn.utils.clip_grad_norm_(system.parameters(), 0.1)


def _batches(dataset: RalfTrainingDataset | None, seed: int) -> BatchFactory:
    length = SMOKE_STEPS * 2 if dataset is None else len(dataset)
    if dataset is not None and MINIMUM_STEPS * BATCH_SIZE > length:
        raise RuntimeError(
            f"training stream has {length} samples; {MINIMUM_STEPS * BATCH_SIZE} are needed"
        )
    permutation = torch.randperm(length, generator=torch.Generator().manual_seed(seed))
    permutation_hash = stages._serialized_sha256(permutation)
    seen: dict[int, dict[str, object]] = {}

    def batch_for_step(index: int) -> tuple[Batch, dict[str, object]]:
        if dataset is None:
            batch: Batch = {
                "features": torch.tensor(
                    [[0.1 + index, 0.2, 0.3], [0.4, 0.5 + index, 0.6]]
                ),
                "target": torch.tensor([[0.7], [0.9]]),
            }
            cursor = index + 1
        else:
            start, cursor = index * BATCH_SIZE, (index + 1) * BATCH_SIZE
            indices = permutation[start:cursor].tolist()
            reseed(seed + index)
            samples = [dataset[position] for position in indices]
            batch = stages.collate_training_batch(samples)
        state = {
            "seed": seed,
            "cursor": cursor,
            "batch_sha256": stages._serialized_sha256(batch),
            "permutation_sha256": permutation_hash if dataset is not None else None,
        }
        if seen.setdefault(index, state) != state:
            raise RuntimeError(f"sampler state differs at step {index + 1}")
        return batch, state

    return batch_for_step


def _losses(kind: str, device: torch.device, seed: int) -> LossPair:
    def calculate(
        first: System, second: System, batch: Batch, index: int
    ) -> tuple[Tensor, Tensor]:
        if kind == "smoke":
            features, target = (
                cast(Tensor, batch["features"]),
                cast(Tensor, batch["target"]),
            )
            torch.manual_seed(seed + index)
            first_draw = torch.rand_like(features)
            first_loss = torch.nn.functional.mse_loss(
                first(features + first_draw), target
            )
            return first_loss, torch.nn.functional.mse_loss(
                second(features + first_draw), target
            )

        if kind == "cross":
            package = cast(stages.RalfTrainingModule, second)
            reference = first
            raw = cast(stages.RalfTrainingBatch, batch)
            package.train()
            reseed(seed + index)
            package_loss = package.training_step(stages._move_batch(raw, device), index)
            reference.train()
            reseed(seed + index)
            inputs, targets = vendor_preprocess(reference, raw)
            inputs, targets = (
                stages._vendor_move(inputs, device),
                stages._vendor_move(targets, device),
            )
            _, losses = cast(VendorTrainingModel, reference).train_loss(
                cast(dict[str, object], inputs), cast(dict[str, object], targets)
            )
            return losses["nll_loss"], package_loss

        first = cast(stages.RalfTrainingModule, first)
        second = cast(stages.RalfTrainingModule, second)
        training_batch = stages._move_batch(
            cast(stages.RalfTrainingBatch, batch), device
        )
        reseed(seed + index)
        first_loss = first.training_step(training_batch, index)
        reseed(seed + index)
        return first_loss, second.training_step(training_batch, index)

    return calculate


def _phase(
    name: str,
    systems: tuple[System, System],
    optimizers: tuple[torch.optim.Optimizer, torch.optim.Optimizer],
    steps: int,
    batches: BatchFactory,
    losses: LossPair,
    output: Path,
) -> int | None:
    _assert_tf32_disabled()
    first, second = systems
    trace = output / f"{name}.jsonl"
    exceedance = None
    with trace.open("x", encoding="utf-8") as stream:
        for index in range(steps):
            try:
                batch, sampler = batches(index)
            except StopIteration as exc:
                raise RuntimeError(f"{name} stopped before step {index + 1}") from exc
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            first_loss, second_loss = losses(first, second, batch, index)
            first_value, second_value = (
                float(first_loss.detach()),
                float(second_loss.detach()),
            )
            _finite(first_value, "first loss", index + 1)
            _finite(second_value, "second loss", index + 1)
            first_loss.backward()
            second_loss.backward()
            first_norm = float(stages._gradient_l2_norm(_model(first)).item())
            second_norm = float(stages._gradient_l2_norm(_model(second)).item())
            _finite(first_norm, "first gradient norm", index + 1)
            _finite(second_norm, "second gradient norm", index + 1)
            for system, optimizer in zip(systems, optimizers, strict=True):
                _clip(system, optimizer)
                optimizer.step()
            difference = _parameter_difference(first, second)
            relative = abs(second_value - first_value) / max(
                abs(first_value), torch.finfo(torch.float32).eps
            )
            _finite(relative, "relative loss difference", index + 1)
            if relative > LOSS_EXCEEDANCE and exceedance is None:
                exceedance = index + 1
            # The 1e-3 threshold attributes divergence to the perturbation; it is not a separate limit.
            row = {
                "step": index + 1,
                "loss": [first_value, second_value],
                "gradient_norm": [first_norm, second_norm],
                "max_parameter_difference": difference,
                "sampler_state": sampler,
            }
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    return exceedance


def _inputs(
    cache: Path, data_root: Path
) -> tuple[stages.RalfConfig, stages.RalfDataModule]:
    config = stages._dataset_config("cgl", cache, "label")
    train, validation = (
        stages._retrieval_path(cache, "cgl", "train"),
        stages._retrieval_path(cache, "cgl", "val"),
    )
    data = stages.RalfDataModule(
        config=config,
        data_root=str(data_root),
        retrieval_index_path=str(train),
        validation_retrieval_index_path=str(validation),
        batch_size=BATCH_SIZE,
        num_workers=0,
    )
    data.setup("fit")
    if data.train_dataset is None:
        raise RuntimeError("CGL label training dataset was not initialized")
    return config, data


def _probe(output: Path, seed: int, smoke: bool) -> dict[str, object]:
    if smoke:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise RuntimeError("--cpu-smoke requires CUDA_VISIBLE_DEVICES to be empty")
        os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
        reseed(seed)
        package: System = torch.nn.Linear(3, 1)
        reference: System = copy.deepcopy(package)
        config, data, device, steps = None, None, torch.device("cpu"), SMOKE_STEPS
    else:
        if os.environ.get("PARITY_REQUIRE") != "1":
            raise RuntimeError(
                "PARITY_REQUIRE=1 is required for the real lockstep probe"
            )
        if (
            not torch.cuda.is_available()
            or torch.cuda.device_count() != 1
            or not os.environ.get("CUDA_VISIBLE_DEVICES")
        ):
            raise RuntimeError(
                "the real probe requires one explicitly selected CUDA device"
            )
        cache_value = os.environ.get("RALF_CACHE_DIR")
        if not cache_value:
            raise RuntimeError("RALF_CACHE_DIR is required")
        cache = Path(cache_value)
        if not cache.is_absolute():
            raise RuntimeError("RALF_CACHE_DIR must be absolute")
        data_root = stages._data_root(cache)
        os.environ["RALF_CACHE_DIR"], os.environ["RALF_DATA_ROOT"] = (
            str(cache),
            str(data_root),
        )
        config, data = _inputs(cache, data_root)
        device, steps = torch.device("cuda"), MINIMUM_STEPS
        package, reference, _ = stages._models(config, cache, device, seed, "label")

    package_model = _model(package)
    initial = {
        name: value.detach().cpu().clone()
        for name, value in package_model.state_dict().items()
    }
    perturbed, _ = _perturbed_state(package_model)
    package_model.load_state_dict(perturbed, strict=True)
    batches = _batches(None if data is None else data.train_dataset, seed)
    if smoke:
        reference_optimizer = torch.optim.AdamW(reference.parameters(), foreach=False)
        package_optimizer = torch.optim.AdamW(package.parameters(), foreach=False)
    else:
        package_optimizer, reference_optimizer = stages._optimizer_for(
            cast(stages.RalfTrainingModule, package), reference
        )

    def run_phase(
        name: str,
        systems: tuple[System, System],
        optimizers: tuple[torch.optim.Optimizer, torch.optim.Optimizer],
        kind: str,
    ) -> int | None:
        return _phase(
            name,
            systems,
            optimizers,
            steps,
            batches,
            _losses(kind, device, seed),
            output,
        )

    cross = run_phase(
        "cross_system",
        (reference, package),
        (reference_optimizer, package_optimizer),
        "smoke" if smoke else "cross",
    )

    if not smoke:
        del reference, reference_optimizer, package_optimizer
        gc.collect()
        torch.cuda.empty_cache()
    package_model.load_state_dict(initial, strict=True)
    perturbed_model: System = copy.deepcopy(package)
    _model(perturbed_model).load_state_dict(perturbed, strict=True)
    if smoke:
        baseline_optimizer, perturbed_optimizer = (
            torch.optim.AdamW(package.parameters(), foreach=False),
            torch.optim.AdamW(perturbed_model.parameters(), foreach=False),
        )
    else:
        baseline_optimizer, perturbed_optimizer = (
            _optimizer(cast(stages.RalfTrainingModule, package)),
            _optimizer(cast(stages.RalfTrainingModule, perturbed_model)),
        )
    noise = run_phase(
        "noise_floor",
        (package, perturbed_model),
        (baseline_optimizer, perturbed_optimizer),
        "smoke" if smoke else "noise",
    )
    passed = cross is None or (noise is not None and noise <= cross)
    return {
        "passed": passed,
        "gate_eligible": not smoke,
        "first_exceedance": {"cross_system": cross, "noise_floor": noise},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cpu-smoke", action="store_true")
    args = parser.parse_args()
    if not args.output.is_absolute():
        raise SystemExit("--output must be an absolute path")
    output = args.output.resolve()
    allowed = ROOT.joinpath(
        ".cache", "ralf", "training-reproduction", "cgl", "label", "lockstep"
    )
    if not output.is_relative_to(allowed):
        raise SystemExit(f"--output must be under {allowed}")
    output.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    summary = _probe(output, args.seed, args.cpu_smoke)
    summary_text = json.dumps(summary, sort_keys=True, allow_nan=False)
    (output / "summary.json").write_text(summary_text + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True, allow_nan=False))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
