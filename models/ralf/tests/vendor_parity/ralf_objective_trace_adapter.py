import hashlib
import importlib
import json
import math
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Callable, Protocol, TextIO, cast

import torch
from lightning.pytorch import Callback, LightningModule, Trainer
from torch import Tensor

ROOT = Path(__file__).resolve().parents[4]


_TraceComplete: type[Exception] = type("_TraceComplete", (Exception,), {})


class _Hooks(Protocol):
    preprocess: Callable[..., object]
    step: Callable[..., object]
    add_scalar: Callable[..., object]
    log_metrics: Callable[..., object]


# fmt: off
def _batch_hash(batch: Mapping[str, object], key: str) -> str:
    ids = batch.get(key)
    if not isinstance(ids, Sequence) or isinstance(ids, (str, bytes)):
        raise RuntimeError(f"training batch has no ordered {key!r}")
    return hashlib.sha256(json.dumps(list(ids), separators=(",", ":")).encode()).hexdigest()


def _number(value: object) -> float:
    if isinstance(value, Tensor):
        value = value.detach().cpu().item()
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise RuntimeError("observed value is not a finite scalar")
    return float(value)


class TraceFiles:
    def __init__(self, system: str, seed: int, config: bytes) -> None:
        metadata = dict(system=system, seed=seed, optimizer="generator",
                        config_sha256=hashlib.sha256(config).hexdigest(),
                        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                        smoothing_rule="arithmetic_mean_since_previous_log")
        self.updates, self.events = (Path(os.environ[key]).open("w", encoding="utf-8", buffering=1) for key in ("RALF_OBJECTIVE_UPDATES_PATH", "RALF_OBJECTIVE_LOGGER_EVENTS_PATH"))
        for stream in (self.updates, self.events):
            self.row(stream, "metadata", **metadata)
        self.count = self.event_end = self.event_count = 0

    @staticmethod
    def row(stream: TextIO, record: str, **values: object) -> None:
        stream.write(json.dumps({"record": record, **values}, sort_keys=True) + "\n")

    def update(self, objective: object, batch_sha256: str) -> None:
        self.count += 1
        self.row(self.updates, "update", optimizer="generator", update=self.count, batch_sha256=batch_sha256, objective=_number(objective))

    def event(self, objective: object, native_index: object) -> bool:
        end = self.count
        if self.count <= self.event_end:
            raise RuntimeError("logger event did not follow an optimizer update")
        self.event_count += 1
        self.row(self.events, "logger_event", optimizer="generator", logger_index=self.event_count, native_logger_index=native_index, start_update=self.event_end + 1, end_update=end, objective=_number(objective))
        self.event_end = self.count
        return end >= int(os.environ["RALF_OBJECTIVE_MINIMUM_UPDATES"])

    def close(self) -> None:
        self.updates.close()
        self.events.close()


class RalfObjectiveTraceCallback(Callback):
    def __init__(self) -> None:
        self.trace: TraceFiles | None = None
        self.logger: tuple[_Hooks, Callable[..., object]] | None = None

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        del pl_module
        if trainer.accumulate_grad_batches != 1 or len(trainer.optimizers) != 1 or len(trainer.loggers) != 1:
            raise RuntimeError("trace requires one optimizer update per batch and one logger")
        config = Path(sys.argv[sys.argv.index("--config") + 1]).read_bytes()
        trace = TraceFiles("package", int(os.environ["RALF_OBJECTIVE_SEED"]), config)
        logger = cast(_Hooks, trainer.loggers[0])
        original = logger.log_metrics

        def observe(metrics: Mapping[str, object], step: int | None = None) -> object:
            result = original(metrics, step)
            if (loss := metrics.get("train_loss_epoch")) is not None:
                if trace.event(loss, step):
                    trainer.should_stop = True
            return result

        self.trace, self.logger = trace, (logger, original)
        logger.log_metrics = observe

    def on_train_batch_end(self, trainer: Trainer, pl_module: LightningModule, outputs: object, batch: object, batch_idx: int) -> None:
        del pl_module, batch_idx
        trace = self.trace
        if trace is None or trainer.global_step != trace.count + 1 or not isinstance(batch, Mapping):
            raise RuntimeError("batch did not complete one traced optimizer update")
        loss = outputs.get("loss") if isinstance(outputs, Mapping) else outputs
        trace.update(loss, _batch_hash(cast(Mapping[str, object], batch), "sample_ids"))

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        del trainer, pl_module
        if self.trace is None or self.trace.event_end != self.trace.count:
            raise RuntimeError("native logger events did not cover package updates")
        if self.logger is not None:
            logger, original = self.logger
            logger.log_metrics = original
        self.trace.close()


def _observe_writer(writer: _Hooks, trace: TraceFiles) -> None:
    add_scalar = writer.add_scalar

    def observe(tag: str, value: object, step: int | None = None, *args: object, **kwargs: object) -> object:
        result = add_scalar(tag, value, step, *args, **kwargs)
        if tag == "train_on_epoch/G/total" and trace.event(value, step):
            raise _TraceComplete
        return result

    writer.add_scalar = observe
    setattr(trace, "close", lambda close=trace.close: (setattr(writer, "add_scalar", add_scalar), close()))


def _observe_training(models: Mapping[str, object], optimizers: Mapping[str, object], trace: TraceFiles) -> Callable[[], None]:
    if set(optimizers) != {"gen"}:
        raise RuntimeError("trace expects only the generator optimizer")
    model, optimizer = cast(_Hooks, models["gen"]), cast(_Hooks, optimizers["gen"])
    old_pre, old_step, old_back = model.preprocess, optimizer.step, torch.Tensor.backward
    batch_hash: str | None = None
    pending: tuple[float, str] | None = None

    def preprocess(inputs: Mapping[str, object]) -> object:
        nonlocal batch_hash
        batch_hash = _batch_hash(inputs, "id")
        return old_pre(inputs)

    def backward(self: Tensor, gradient: Tensor | None = None, retain_graph: bool | None = None, create_graph: bool = False, inputs: tuple[Tensor, ...] | None = None) -> None:
        nonlocal pending
        old_back(self, gradient, retain_graph, create_graph, inputs)
        if self.numel() == 1 and batch_hash is not None:
            pending = (_number(self), batch_hash)

    def step(*args: object, **options: object) -> object:
        nonlocal pending
        if pending is None:
            raise RuntimeError("optimizer step has no observed objective")
        result = old_step(*args, **options)
        trace.update(*pending)
        pending = None
        return result

    model.preprocess, optimizer.step, torch.Tensor.backward = preprocess, step, backward

    def restore() -> None:
        model.preprocess, optimizer.step, torch.Tensor.backward = old_pre, old_step, old_back

    return restore


def run_package(arguments: list[str]) -> None:
    arguments.append("--trainer.callbacks=[ralf_objective_trace_adapter.RalfObjectiveTraceCallback]")
    from traingen.lightning.cli import main as traingen_main
    traingen_main(args=arguments)


def run_original(arguments: list[str]) -> None:
    sys.path.insert(0, str(ROOT / "vendor" / "ralf"))
    module = importlib.import_module("image2layout.train.train")
    old_worker, old_train, old_writer = cast(Callable[..., object], module.main_worker), cast(Callable[..., object], module.train), cast(Callable[..., object], module.SummaryWriter)

    def worker(rank: int, world_size: int, config: object) -> object:
        from omegaconf import OmegaConf
        trace = TraceFiles("original", int(os.environ["RALF_OBJECTIVE_SEED"]), OmegaConf.to_yaml(config, resolve=True).encode())

        def train(**kwargs: object) -> object:
            models, optimizers = kwargs.get("models"), kwargs.get("optimizers")
            if not isinstance(models, Mapping) or not isinstance(optimizers, Mapping):
                raise RuntimeError("training call has no model and optimizer mappings")
            restore = _observe_training(cast(Mapping[str, object], models), cast(Mapping[str, object], optimizers), trace)
            try:
                return old_train(**kwargs)
            finally:
                restore()

        def writer(*args: object, **kwargs: object) -> object:
            instance = cast(_Hooks, old_writer(*args, **kwargs))
            _observe_writer(instance, trace)
            return instance

        setattr(module, "train", train)
        setattr(module, "SummaryWriter", writer)
        try:
            try:
                old_worker(rank, world_size, config)
            except _TraceComplete:
                pass
        finally:
            setattr(module, "train", old_train)
            setattr(module, "SummaryWriter", old_writer)
            trace.close()

    setattr(module, "main_worker", worker)
    old_argv, sys.argv = sys.argv, [sys.argv[0], *arguments]
    try:
        module.main()
    finally:
        setattr(module, "main_worker", old_worker)
        sys.argv = old_argv


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in {"original", "package"}:
        raise SystemExit("usage: objective_trace_adapter.py <original|package> ...")
    {"original": run_original, "package": run_package}[sys.argv[1]](sys.argv[2:])
# fmt: on
