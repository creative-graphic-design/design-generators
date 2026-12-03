"""Run a production trainer while checking each update against a saved stream."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

_ROOT = Path(__file__).resolve().parents[4]
_ID_KEY = "__loss_stream_sample_id"
_FINGERPRINT_KEY = "__loss_stream_fingerprint"


def _load_stream(stream_dir: Path, dataset: str, seed: int, updates: int):
    manifest = json.loads((stream_dir / "manifest.json").read_text(encoding="utf-8"))
    comparison = manifest.get("comparison", {})
    status = comparison.get("status", manifest.get("status"))
    if (
        manifest.get("dataset") != dataset
        or manifest.get("seed") != seed
        or status != "passed"
    ):
        raise RuntimeError("S4 stream manifest does not match dataset and seed")
    stream_path = stream_dir / "train-indices.txt"
    payload = stream_path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != manifest["stream_sha256"]["train"]:
        raise RuntimeError("S4 train stream hash does not match its manifest")
    expected = [int(value) for value in payload.decode().splitlines()]
    required = updates * 256
    if len(expected) < required:
        raise RuntimeError(f"S4 stream has fewer than {required} sample IDs")
    return expected, digest


def _record_update(file_obj, update: int, indices: list[int]) -> None:
    file_obj.write(json.dumps({"update": update, "sample_ids": indices}) + "\n")
    file_obj.flush()


def _run_provenance(root: Path) -> dict[str, str | bool]:
    from capture_flex_dm_training_s4 import _worktree_provenance

    return _worktree_provenance(root)


def _package_model_path(dataset: str) -> Path:
    model_path = Path(
        os.environ.get(
            "FLEX_DM_CONVERTED_DIR",
            _ROOT / ".cache" / "flex-dm" / "converted",
        )
    )
    if model_path.name == "converted":
        model_path /= f"flex-dm-{dataset}"
    return model_path.resolve()


def _original_checkpoint_path(dataset: str) -> Path:
    from training_reference import original_variant_root

    return (original_variant_root(dataset) / "checkpoints" / "best.ckpt").resolve()


def _checkpoint_sha256(checkpoint_prefix: Path) -> str:
    files = sorted(checkpoint_prefix.parent.glob(f"{checkpoint_prefix.name}*"))
    if not files:
        raise FileNotFoundError(
            f"missing TensorFlow checkpoint files: {checkpoint_prefix}"
        )

    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_provenance(
    original_checkpoint: Path, converted_dir: Path
) -> dict[str, str | bool]:
    report_path = converted_dir / "conversion_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.get("strict") is not True:
        raise RuntimeError(f"conversion report is not strict: {report_path}")
    report_hash = report.get("source_checkpoint_sha256")
    original_hash = _checkpoint_sha256(original_checkpoint)
    if report_hash != original_hash:
        raise RuntimeError(
            "converted source checkpoint hash differs from the original best.ckpt"
        )
    weights_path = converted_dir / "model.safetensors"
    return {
        "original_best_checkpoint_path": str(original_checkpoint.resolve()),
        "original_best_checkpoint_sha256": original_hash,
        "package_model_safetensors_sha256": hashlib.sha256(
            weights_path.read_bytes()
        ).hexdigest(),
        "conversion_report_source_checkpoint_sha256": report_hash,
        "conversion_report_strict": True,
    }


def _loaded_package_module_paths(root: Path) -> dict[str, str]:
    from capture_flex_dm_training_s4 import _package_module_paths

    return _package_module_paths(root)


def _checked_entrypoint(root: Path, entrypoint: Callable[[], None]) -> dict[str, str]:
    _loaded_package_module_paths(root)
    entrypoint()
    return _loaded_package_module_paths(root)


def _check_before_first_step(root: Path, update: int) -> None:
    if update == 0:
        _loaded_package_module_paths(root)


def _production_wiring(
    system: str, package_wiring: dict[str, object] | None = None
) -> dict[str, object]:
    if system == "original":
        from loss_envelope import required_counts

        validation_freq = 10
        return {
            "logger": {
                "type": "tf.keras.callbacks.TensorBoard",
                "tag": "epoch_loss",
                "interval": "epoch",
                "directory": "original-cli-run/logs",
            },
            "checkpoint": {
                "type": "tf.keras.callbacks.ModelCheckpoint",
                "monitor": "val_total_score",
                "mode": "max",
                "save_best_only": True,
                "save_weights_only": True,
            },
            "validation_cadence": {
                "configured_validation_freq": validation_freq,
                "effective_validation_freq_by_dataset": {
                    dataset: min(validation_freq, required_counts(dataset)["epochs"])
                    for dataset in ("crello", "rico")
                },
            },
            "scheduler": "none",
        }

    if package_wiring is None:
        raise RuntimeError("package production wiring was not resolved by Lightning")

    return {
        "logger": {
            "type": "Lightning default logger",
            "objective": "train_loss",
            "on_step": True,
            "on_epoch": True,
            "log_every_n_steps": 1,
        },
        "checkpoint": package_wiring["checkpoint"],
        "validation_cadence": package_wiring["validation_cadence"],
        "scheduler": "none; configure_optimizers returns KerasAdam",
    }


def _launch_package_workspace(args) -> None:
    command = [
        "uv",
        "run",
        "--locked",
        "--no-sync",
        "--package",
        "flex-dm",
        "--extra",
        "training",
        "python",
        str(Path(__file__).resolve()),
        "--system",
        "package",
        "--dataset",
        args.dataset,
        "--seed",
        str(args.seed),
        "--updates",
        str(args.updates),
        "--asset-dir",
        str(args.asset_dir),
        "--stream-dir",
        str(args.stream_dir.resolve()),
        "--output-dir",
        str(args.output_dir.resolve()),
        "--workspace-package-worker",
    ]
    subprocess.run(command, cwd=_ROOT, check=True)


def _run_original(args, expected: list[int], output_dir: Path, checkpoint: Path):
    import tensorflow as tf

    if tf.__version__ != "2.15.1":
        raise RuntimeError(f"expected TensorFlow 2.15.1, got {tf.__version__}")
    visible_devices = os.environ["CUDA_VISIBLE_DEVICES"]
    physical_gpus = tf.config.list_physical_devices("GPU")
    if args.updates == 50 and (visible_devices != "" or physical_gpus):
        raise RuntimeError("50-update live-fit checks must run with no GPU visible")
    if args.updates > 50 and (visible_devices not in {"0", "1"} or not physical_gpus):
        raise RuntimeError("full original runs require GPU 0 or GPU 1")
    if os.environ.get("PYTHONHASHSEED") != str(args.seed):
        raise RuntimeError("PYTHONHASHSEED must be set before Python starts")
    if os.environ.get("TF_DETERMINISTIC_OPS") != "1":
        raise RuntimeError("TF_DETERMINISTIC_OPS=1 is required")
    tf.config.experimental.enable_op_determinism()
    tf32_settings = {
        "tensorflow_tensor_float_32_execution": tf.config.experimental.tensor_float_32_execution_enabled()
    }

    from capture_flex_dm_training_s4 import _fingerprint_map
    from traingen_parity.tensorflow_compat import (
        install_keras_preprocessing_compat,
    )
    from capture_flex_dm_training_s4 import _install_tfrecord_protobuf

    install_keras_preprocessing_compat()
    _install_tfrecord_protobuf()

    vendor_path = _ROOT / "vendor" / "flex-dm"
    for path in (vendor_path, vendor_path / "src" / "mfp"):
        sys.path.insert(0, str(path))
    from mfp.data.spec import DataSpec
    from mfp.main import main as original_main
    from mfp.models.mfp import MFP
    from capture_flex_dm_training_s4 import _original_cli_args
    from training_reference import original_args
    from loss_envelope import assert_batch_ids

    asset_dir = Path(args.asset_dir)
    data_dir = asset_dir / "data" / args.dataset
    if (data_dir / args.dataset).is_dir():
        data_dir /= args.dataset
    fingerprints, _sample_ids = _fingerprint_map(tf, data_dir, args.dataset, "train")

    raw_tfrecord_dataset = tf.data.TFRecordDataset

    def mark_record(serialized):
        fingerprint = tf.raw_ops.Fingerprint(
            data=tf.expand_dims(serialized, 0), method="farmhash64"
        )
        return serialized, tf.squeeze(fingerprint, axis=0)

    def instrumented_tfrecord_dataset(*dataset_args, **dataset_kwargs):
        return raw_tfrecord_dataset(*dataset_args, **dataset_kwargs).map(mark_record)

    tf.data.TFRecordDataset = instrumented_tfrecord_dataset
    raw_parse = DataSpec.parse_fn

    def parse_with_fingerprint(spec, serialized, fingerprint):
        parsed = raw_parse(spec, serialized)
        parsed[_FINGERPRINT_KEY] = fingerprint
        return parsed

    DataSpec.parse_fn = parse_with_fingerprint

    original_train_step = MFP.train_step
    original_test_step = MFP.test_step
    original_compile = MFP.compile
    state = {
        "examples": 0,
        "updates": 0,
        "checkpoint_optimizer_state_discarded": False,
    }
    ids_path = output_dir / "update-sample-ids.jsonl"
    with ids_path.open("x", encoding="utf-8") as ids_file:

        def checked_train_step(model, data):
            _check_before_first_step(_ROOT, state["updates"])
            if not isinstance(data, dict) or _FINGERPRINT_KEY not in data:
                raise RuntimeError("production fit did not receive instrumented IDs")
            fingerprint_rows = data.pop(_FINGERPRINT_KEY).numpy()
            if len(fingerprint_rows) != 256:
                raise RuntimeError("original production run received a partial batch")
            received = [fingerprints[bytes(row)] for row in fingerprint_rows]
            start = state["examples"]
            wanted = expected[start : start + len(received)]
            assert_batch_ids(wanted, received, state["updates"] + 1)
            before = int(model.optimizer.iterations.numpy())
            if before != state["updates"]:
                raise RuntimeError("original Adam optimizer did not start from zero")
            result = original_train_step(model, data)
            after = int(model.optimizer.iterations.numpy())
            if after != before + 1:
                raise RuntimeError("original train_step did not complete one update")
            state["examples"] += len(received)
            state["updates"] += 1
            _record_update(ids_file, state["updates"], received)
            if state["updates"] % 10 == 0 or state["updates"] == args.updates:
                print(f"completed {state['updates']} optimizer updates", flush=True)
            return result

        def strip_test_fingerprint(model, data):
            if isinstance(data, dict):
                data.pop(_FINGERPRINT_KEY, None)
            return original_test_step(model, data)

        def compile_with_fresh_optimizer(model, *compile_args, **compile_kwargs):
            # The released checkpoint has old optimizer slots; this run starts fresh.
            deferred = getattr(model, "_deferred_dependencies", None)
            if deferred is not None and "optimizer" in deferred:
                deferred.pop("optimizer")
                state["checkpoint_optimizer_state_discarded"] = True
            return original_compile(model, *compile_args, **compile_kwargs)

        MFP.train_step = checked_train_step
        MFP.test_step = strip_test_fingerprint
        MFP.compile = compile_with_fresh_optimizer
        import mfp.train as trainer

        original_callbacks = trainer.get_callbacks

        class StopAtUpdates(tf.keras.callbacks.Callback):
            def on_train_batch_end(self, batch, logs=None):
                del batch, logs
                if int(self.model.optimizer.iterations.numpy()) >= args.updates:
                    self.model.stop_training = True

        trainer.get_callbacks = lambda *call_args, **call_kwargs: [
            *original_callbacks(*call_args, **call_kwargs),
            StopAtUpdates(),
        ]
        if args.updates == 50:
            MFP.evaluate = lambda self, *call_args, **call_kwargs: []
            MFP.save_weights = lambda self, *call_args, **call_kwargs: None

        params = original_args(args.dataset)
        if not checkpoint.with_suffix(".ckpt.index").is_file():
            raise FileNotFoundError(f"missing Ours-EXP-FT checkpoint: {checkpoint}")
        from math import ceil

        from mfp.data import DataSpec as OriginalDataSpec

        dataspec = OriginalDataSpec(args.dataset, str(data_dir), batch_size=256)
        steps_per_epoch = dataspec.steps_per_epoch("train")
        from loss_envelope import decision_eligible, required_counts

        counts = required_counts(args.dataset)
        if (
            decision_eligible(args.dataset, args.updates)
            and steps_per_epoch != counts["updates_per_epoch"]
        ):
            raise RuntimeError("original training steps per epoch differ from protocol")
        if args.updates > 50 and args.updates % steps_per_epoch:
            raise ValueError("full runs must end at an original epoch boundary")
        epochs = ceil(args.updates / steps_per_epoch)
        if args.updates == 50:
            epochs = max(10, epochs)
        sys.argv = _original_cli_args(
            args.dataset,
            data_dir,
            output_dir / "original-cli-run",
            args.seed,
            params,
            num_epochs=epochs,
            weights=checkpoint,
        )
        module_paths = _checked_entrypoint(_ROOT, original_main)

    if state["updates"] != args.updates or state["examples"] != args.updates * 256:
        raise RuntimeError(
            f"original fit completed {state['updates']} updates, expected {args.updates}"
        )
    return (
        state["updates"],
        tf32_settings,
        {
            "checkpoint_optimizer_state_discarded": state[
                "checkpoint_optimizer_state_discarded"
            ]
        },
        module_paths,
    )


def _run_package(args, expected: list[int], output_dir: Path, model_path: Path):
    import torch
    from lightning.pytorch.callbacks import ModelCheckpoint

    from flex_dm.training.dataset import FlexDmTfrecordDataset
    from flex_dm.training.lightning_module import FlexDmTrainingModule
    from loss_envelope import assert_batch_ids
    from traingen.lightning.cli import lightning_cli_class, main as traingen_main

    visible_devices = os.environ["CUDA_VISIBLE_DEVICES"]
    if args.updates == 50 and (visible_devices != "" or torch.cuda.is_available()):
        raise RuntimeError("50-update live-fit checks must run with no GPU visible")
    if args.updates > 50 and (
        visible_devices not in {"0", "1"} or not torch.cuda.is_available()
    ):
        raise RuntimeError("full package runs require GPU 0 or GPU 1")

    original_getitem = FlexDmTfrecordDataset.__getitem__
    original_collate = FlexDmTfrecordDataset.collate_fn
    original_training_step = FlexDmTrainingModule.training_step
    original_optimizer_step = FlexDmTrainingModule.optimizer_step
    original_validation_step = FlexDmTrainingModule.validation_step
    state = {
        "examples": 0,
        "batches": 0,
        "updates": 0,
        "pending": None,
        "pending_loss": None,
    }
    ids_path = output_dir / "update-sample-ids.jsonl"
    losses_path = output_dir / "update-objectives.jsonl"

    def getitem(dataset, index):
        item = original_getitem(dataset, index)
        if dataset.sample_order is None:
            raise RuntimeError("package data module did not load the S4 sample order")
        item[_ID_KEY] = torch.tensor(dataset.sample_order[index], dtype=torch.long)
        return item

    def collate(dataset, examples):
        ids = torch.stack([example.pop(_ID_KEY) for example in examples])
        batch = original_collate(dataset, examples)
        batch[_ID_KEY] = ids
        return batch

    def checked_training_step(module, batch, batch_idx):
        _check_before_first_step(_ROOT, state["updates"])
        if _ID_KEY not in batch:
            raise RuntimeError("package training step did not receive stream IDs")
        received = batch.pop(_ID_KEY).detach().cpu().tolist()
        if len(received) != 256:
            raise RuntimeError("package production run received a partial batch")
        if module.global_step != state["updates"]:
            raise RuntimeError("package optimizer step count differs from batch count")
        start = state["examples"]
        wanted = expected[start : start + len(received)]
        assert_batch_ids(wanted, received, state["updates"] + 1)
        if state["pending"] is not None:
            raise RuntimeError(
                "more than one package training batch preceded an update"
            )
        state["examples"] += len(received)
        state["batches"] += 1
        state["pending"] = received
        result = original_training_step(module, batch, batch_idx)
        state["pending_loss"] = float(result.detach().cpu())
        return result

    def checked_validation_step(module, batch, batch_idx):
        batch.pop(_ID_KEY, None)
        return original_validation_step(module, batch, batch_idx)

    with (
        ids_path.open("x", encoding="utf-8") as ids_file,
        losses_path.open("x", encoding="utf-8") as losses_file,
    ):

        def checked_optimizer_step(module, *step_args, **step_kwargs):
            result = original_optimizer_step(module, *step_args, **step_kwargs)
            if state["pending"] is None or state["pending_loss"] is None:
                raise RuntimeError(
                    "package optimizer update has no recorded batch loss"
                )
            state["updates"] += 1
            _record_update(ids_file, state["updates"], state["pending"])
            losses_file.write(
                json.dumps(
                    {
                        "update": state["updates"],
                        "objective": state["pending_loss"],
                    }
                )
                + "\n"
            )
            losses_file.flush()
            state["pending"] = None
            state["pending_loss"] = None
            if state["updates"] % 10 == 0 or state["updates"] == args.updates:
                print(f"completed {state['updates']} optimizer updates", flush=True)
            return result

        FlexDmTfrecordDataset.__getitem__ = getitem
        FlexDmTfrecordDataset.collate_fn = collate
        FlexDmTrainingModule.training_step = checked_training_step
        FlexDmTrainingModule.validation_step = checked_validation_step
        FlexDmTrainingModule.optimizer_step = checked_optimizer_step

        config = (
            _ROOT
            / "models"
            / "flex-dm"
            / "configs"
            / "training"
            / f"flex_dm_{args.dataset}.yaml"
        )
        data_dir = Path(args.asset_dir) / "data" / args.dataset
        if (data_dir / args.dataset).is_dir():
            data_dir /= args.dataset
        tf32_values = {
            "torch_cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "torch_cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        }
        accelerator = "cpu" if os.environ.get("CUDA_VISIBLE_DEVICES") == "" else "cuda"
        fit_args = [
            "fit",
            "--config",
            str(config),
            "--seed_everything",
            str(args.seed),
            "--trainer.accelerator",
            accelerator,
            "--trainer.devices",
            "1",
            "--trainer.deterministic",
            "true",
            "--trainer.max_steps",
            str(args.updates),
            "--trainer.accumulate_grad_batches",
            "1",
            "--trainer.log_every_n_steps",
            "1",
            "--trainer.default_root_dir",
            str(output_dir / "package-cli-run"),
            "--data.init_args.data_dir",
            str(data_dir),
            "--data.init_args.train_order_path",
            str(args.stream_dir / "train-indices.txt"),
            "--data.init_args.val_order_path",
            str(args.stream_dir / "val-indices.txt"),
            "--model.init_args.model_name_or_path",
            str(model_path),
        ]
        lightning_cli = lightning_cli_class()
        original_instantiate_trainer = lightning_cli.instantiate_trainer
        package_wiring = {}

        def capture_resolved_wiring(cli, *call_args, **call_kwargs):
            trainer = original_instantiate_trainer(cli, *call_args, **call_kwargs)
            checkpoints = [
                callback
                for callback in trainer.callbacks
                if isinstance(callback, ModelCheckpoint)
            ]
            if len(checkpoints) != 1:
                raise RuntimeError(
                    "package training must resolve exactly one checkpoint callback"
                )
            checkpoint = checkpoints[0]
            package_wiring.update(
                {
                    "checkpoint": {
                        "type": (
                            f"{type(checkpoint).__module__}."
                            f"{type(checkpoint).__qualname__}"
                        ),
                        "monitor": checkpoint.monitor,
                        "mode": checkpoint.mode,
                        "source": "Lightning Trainer default callback",
                    },
                    "validation_cadence": {
                        "check_val_every_n_epoch": trainer.check_val_every_n_epoch
                    },
                }
            )
            return trainer

        lightning_cli.instantiate_trainer = capture_resolved_wiring
        try:
            module_paths = _checked_entrypoint(_ROOT, lambda: traingen_main(fit_args))
        finally:
            lightning_cli.instantiate_trainer = original_instantiate_trainer

    if not package_wiring:
        raise RuntimeError("package production wiring was not captured")

    if (
        state["updates"] != args.updates
        or state["batches"] != args.updates
        or state["examples"] != args.updates * 256
        or state["pending"] is not None
    ):
        raise RuntimeError(
            f"package fit recorded {state['updates']} updates, expected {args.updates}"
        )
    return (
        state["updates"],
        tf32_values,
        {"production_wiring": package_wiring},
        module_paths,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=("original", "package"), required=True)
    parser.add_argument("--dataset", choices=("crello", "rico"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--updates", type=int, default=50)
    parser.add_argument(
        "--asset-dir", default=os.environ.get("FLEX_DM_ORIGINAL_ASSET_DIR")
    )
    parser.add_argument("--stream-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workspace-package-worker", action="store_true")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be a non-negative integer")
    if not args.asset_dir:
        parser.error("set --asset-dir or FLEX_DM_ORIGINAL_ASSET_DIR")
    if args.updates < 1:
        parser.error("--updates must be positive")
    if args.workspace_package_worker and args.system != "package":
        parser.error("workspace package worker requires --system package")

    if args.system == "package" and not args.workspace_package_worker:
        _launch_package_workspace(args)
        return

    from loss_envelope import decision_eligible, required_counts

    try:
        is_decision = decision_eligible(args.dataset, args.updates)
    except ValueError as error:
        parser.error(str(error))
    counts = required_counts(args.dataset)
    provenance = _run_provenance(_ROOT)
    if os.environ.get("PYTHONHASHSEED") != str(args.seed):
        raise RuntimeError("PYTHONHASHSEED must be set before Python starts")
    if os.environ.get("CUDA_VISIBLE_DEVICES") is None:
        raise RuntimeError("set CUDA_VISIBLE_DEVICES explicitly")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    if os.environ.get("TF_DETERMINISTIC_OPS") != "1":
        raise RuntimeError("TF_DETERMINISTIC_OPS=1 is required")
    original_checkpoint = _original_checkpoint_path(args.dataset)
    model_path = _package_model_path(args.dataset)
    checkpoint_provenance = _checkpoint_provenance(original_checkpoint, model_path)
    expected, stream_sha256 = _load_stream(
        args.stream_dir, args.dataset, args.seed, args.updates
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    updates, tf32_settings, run_details, module_paths = (
        _run_original(args, expected, args.output_dir, original_checkpoint)
        if args.system == "original"
        else _run_package(args, expected, args.output_dir, model_path)
    )
    ids_path = args.output_dir / "update-sample-ids.jsonl"
    manifest = {
        **provenance,
        "status": "passed",
        "system": args.system,
        "dataset": args.dataset,
        "seed": args.seed,
        "updates": updates,
        "decision_eligible": is_decision,
        "required_counts": counts,
        "batch_size": 256,
        "s4_stream_sha256": stream_sha256,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "pythonhashseed": os.environ["PYTHONHASHSEED"],
        "tf_deterministic_ops": os.environ.get("TF_DETERMINISTIC_OPS"),
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "tf32_settings": tf32_settings,
        "checkpoint_provenance": checkpoint_provenance,
        "run_details": run_details,
        "production_wiring": _production_wiring(
            args.system, run_details.get("production_wiring")
        ),
        "update_sample_ids_sha256": hashlib.sha256(ids_path.read_bytes()).hexdigest(),
        "recorded_update_count": len(ids_path.read_text(encoding="utf-8").splitlines()),
        "production_loss_log": (
            "TensorBoard epoch-end loss"
            if args.system == "original"
            else "update-objectives.jsonl"
        ),
        "update_objectives_sha256": (
            hashlib.sha256(
                (args.output_dir / "update-objectives.jsonl").read_bytes()
            ).hexdigest()
            if args.system == "package"
            else None
        ),
        "recorded_objective_count": (
            len(
                (args.output_dir / "update-objectives.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            )
            if args.system == "package"
            else None
        ),
        "package_module_paths": module_paths,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(manifest, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
