import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol, cast

from flex_dm.data import resolve_original_data_dir
from flex_dm.evaluation import (
    decode_metric_json,
    encode_metric_json,
    validate_finite_prediction_values,
)

JsonValue = bool | float | int | str | None | list["JsonValue"] | dict[str, "JsonValue"]


class _TensorFlowExperimental(Protocol):
    def enable_tensor_float_32_execution(self, enabled: bool) -> None: ...

    def tensor_float_32_execution_enabled(self) -> bool: ...


class _TensorFlowConfig(Protocol):
    experimental: _TensorFlowExperimental


class _TensorFlowModule(Protocol):
    config: _TensorFlowConfig


def _configure_tensorflow_tf32(tf: _TensorFlowModule) -> dict[str, bool]:
    tf.config.experimental.enable_tensor_float_32_execution(False)
    return {
        "tensor_float_32_execution_enabled": (
            tf.config.experimental.tensor_float_32_execution_enabled()
        )
    }


def _read_settings(value: str) -> dict[str, object]:
    settings = json.loads(value)
    if (
        not isinstance(settings, dict)
        or settings.get("dataset_name") not in {"crello", "rico"}
        or settings.get("task_mode") not in {"elem", "pos", "all_feat"}
        or settings.get("seed") != 0
        or settings.get("seed") is False
        or settings.get("device", "cpu") not in {"cpu", "cuda"}
    ):
        raise ValueError("settings require dataset_name, task_mode and seed 0")
    return settings


def _as_list(value: object) -> JsonValue:
    for method in ("detach", "cpu", "numpy", "tolist"):
        value = getattr(value, method, lambda: value)()
    return cast(JsonValue, value)


def _argmax_last(values: JsonValue) -> JsonValue:
    if not isinstance(values, list):
        return values
    if values and isinstance(values[0], list):
        return [_argmax_last(value) for value in values]
    return max(
        range(len(values)), key=lambda index: float(cast(float | int, values[index]))
    )


def _records_from_batch(
    task: str,
    batch: int,
    outputs: Mapping[str, object],
    lengths: object,
    categorical: frozenset[str] = frozenset(),
) -> list[dict[str, object]]:
    raw_lengths = cast(list[JsonValue], _as_list(lengths))
    values: dict[str, list[JsonValue]] = {}
    for key, output in outputs.items():
        items = cast(list[JsonValue], _as_list(output))
        values[key] = cast(
            list[JsonValue],
            _argmax_last(items) if key in categorical else items,
        )

    if task == "elem":
        length_value = (
            raw_lengths[0][0] if isinstance(raw_lengths[0], list) else raw_lengths[0]
        )
        length = int(cast(float | int, length_value)) + 1
        values = {
            key: [[row[index] for index, row in enumerate(rows[:length])]]
            for key, rows in values.items()
        }
        raw_lengths = [length - 1]

    records = []
    for row, raw_length in enumerate(raw_lengths):
        length_value = raw_length[0] if isinstance(raw_length, list) else raw_length
        length = int(cast(float | int, length_value)) + 1
        predictions: dict[str, list[object]] = {}
        for key, batches in values.items():
            items = cast(list[JsonValue], batches[row])[:length]
            predictions[key] = [
                item[0] if isinstance(item, list) and len(item) == 1 else item
                for item in items
            ]
        records.append(
            {"task": task, "batch": batch, "row": row, "predictions": predictions}
        )
    return records


def _build_result(
    predictions: list[dict[str, object]],
    metrics: Mapping[str, object],
) -> dict[str, object]:
    out_of_bounds = 0
    for record in predictions:
        outputs = record["predictions"]
        coordinate_keys = ("left", "top", "width", "height")
        coordinates = [outputs.get(key, []) for key in coordinate_keys]
        if record["task"] not in {"elem", "pos"} or not all(coordinates):
            continue
        for left, top, width, height in zip(*coordinates, strict=True):
            x, y, w, h = (float(value) / 63 for value in (left, top, width, height))
            if x < 0 or y < 0 or w < 0 or h < 0 or x + w > 1 or y + h > 1:
                out_of_bounds += 1
                break
    return {
        "predictions": predictions,
        "prediction_count": len(predictions),
        "out_of_bounds_count": out_of_bounds,
        "prediction_frame": "original_input",
        "metrics": dict(metrics),
    }


def _write_result(path: Path, result: dict[str, object]) -> None:
    validate_finite_prediction_values(cast(JsonValue, result["predictions"]))
    encoded_result = dict(result)
    encoded_result["metrics"] = encode_metric_json(cast(JsonValue, result["metrics"]))
    path.write_text(
        json.dumps(encoded_result, allow_nan=False) + "\n", encoding="utf-8"
    )


def _arguments(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--settings", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def _reference_group(
    group: tuple[str, list[str] | None] | None,
) -> tuple[str, list[str] | None]:
    return ("elem", None) if group is None else group


def _original_import_paths(vendor: Path) -> list[str]:
    return [str(vendor / "src" / "mfp"), str(vendor)]


def _verify_restored_weights(model, checkpoint_path: Path) -> int:
    import numpy as np
    import tensorflow as tf

    from tensorflow.core.protobuf import trackable_object_graph_pb2

    root = tf.train.Checkpoint(**model._trackable_children())
    reader = tf.train.load_checkpoint(str(checkpoint_path))
    graph = trackable_object_graph_pb2.TrackableObjectGraph()
    graph.ParseFromString(reader.get_tensor("_CHECKPOINTABLE_OBJECT_GRAPH"))
    checkpoint_keys: dict[str, str] = {}

    def collect(trackable, node_id: int) -> None:
        saved_children = {
            edge.local_name: edge.node_id for edge in graph.nodes[node_id].children
        }
        for name, child in trackable._trackable_children().items():
            if name not in saved_children:
                continue

            child_id = saved_children[name]
            if isinstance(child, tf.Variable):
                key = next(
                    (
                        attribute.checkpoint_key
                        for attribute in graph.nodes[child_id].attributes
                        if attribute.name == "VARIABLE_VALUE"
                    ),
                    None,
                )
                if key is not None:
                    checkpoint_keys[child.name] = key
            else:
                collect(child, child_id)

    collect(root, 0)
    model_weights = list(model.weights)
    weights = {weight.name: weight for weight in model_weights}
    if (
        len(weights) != len(model_weights)
        or set(weights) != set(checkpoint_keys)
        or len(set(checkpoint_keys.values())) != len(weights)
    ):
        raise RuntimeError("the released checkpoint did not restore every model weight")

    for name, weight in weights.items():
        if not np.array_equal(weight.numpy(), reader.get_tensor(checkpoint_keys[name])):
            raise RuntimeError(
                f"released checkpoint weight differs after restore: {name}"
            )

    return len(weights)


def package_main() -> None:
    parser = _arguments(__doc__ or "Package evaluation adapter")
    args = parser.parse_args()
    settings = _read_settings(args.settings)
    checkpoint = args.weights / "package"
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        prediction_path = Path(temporary) / "predictions.json"
        tf32_path = Path(temporary) / "tf32-settings.json"
        command = ["flex-dm-evaluate"]
        for option, value in (
            ("--checkpoint", checkpoint),
            ("--asset-dir", args.inputs),
            ("--dataset-name", settings["dataset_name"]),
            ("--task-mode", settings["task_mode"]),
            ("--device", settings.get("device", "cpu")),
            ("--prediction-output", prediction_path),
            ("--tf32-record-output", tf32_path),
        ):
            command.extend((option, str(value)))
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode:
            raise RuntimeError(
                "flex-dm-evaluate failed with exit code "
                f"{completed.returncode}:\n{completed.stderr.rstrip()}"
            )

        batches = json.loads(prediction_path.read_text(encoding="utf-8"))
        tf32_settings = json.loads(tf32_path.read_text(encoding="utf-8"))
    metrics = cast(
        Mapping[str, object], decode_metric_json(json.loads(completed.stdout))
    )
    predictions = [
        record
        for batch in batches
        for record in _records_from_batch(
            batch["task"],
            batch["batch"],
            batch["outputs"],
            batch["lengths"],
        )
    ]
    result = _build_result(predictions, metrics)
    result["tf32_settings"] = tf32_settings
    _write_result(args.output, result)


def original_main() -> None:
    parser = _arguments(__doc__ or "Original evaluation adapter")
    parser.add_argument("--reference-python", type=Path, required=True)
    args = parser.parse_args()
    subprocess.run(
        [
            str(args.reference_python),
            str(Path(__file__).resolve()),
            "--weights",
            str(args.weights.resolve()),
            "--inputs",
            str(args.inputs.resolve()),
            "--settings",
            args.settings,
            "--output",
            str(args.output.resolve()),
        ],
        check=True,
        env=os.environ | {"PYTHONDONTWRITEBYTECODE": "1"},
    )


def _original_worker_main() -> None:
    parser = _arguments("Run the read-only original Flex-DM evaluator")
    args = parser.parse_args()
    settings = _read_settings(args.settings)
    if settings.get("device", "cpu") == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    original_dir = args.weights / "original"
    run_args = json.loads((original_dir / "args.json").read_text(encoding="utf-8"))
    if run_args.get("dataset_name") != settings["dataset_name"]:
        raise ValueError("original weights dataset does not match evaluation settings")
    data_dir = resolve_original_data_dir(args.inputs, str(settings["dataset_name"]))
    root = Path(__file__).resolve().parents[4]
    vendor = root / "vendor" / "flex-dm"
    sys.path[:0] = _original_import_paths(vendor)

    import importlib.util
    import tensorflow as tf
    from mfp.models.mfp import MFP

    eval_path = vendor / "eval.py"
    spec = importlib.util.spec_from_file_location("flex_dm_reference_eval", eval_path)
    assert spec is not None and spec.loader is not None
    reference_eval = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference_eval)
    original_call = MFP.call
    state = {"batch": 0, "restored": False}

    def compile_for_inference(model, *compile_args, **compile_kwargs):
        del model, compile_args, compile_kwargs

    def restore_released_checkpoint(model, filepath, *load_args, **load_kwargs):
        del load_args, load_kwargs
        import tensorflow as tf

        checkpoint = tf.train.Checkpoint(**model._trackable_children())
        status = checkpoint.restore(str(filepath))
        status.assert_nontrivial_match()
        status.expect_partial()
        state["checkpoint_path"] = Path(filepath)
        state["restore_status"] = status
        return status

    original_evaluate = reference_eval.evaluate
    captured: list[dict[str, object]] = []
    metrics: dict[str, object] = {}

    def capture_evaluate(eval_args, model, data, input_columns, group):
        group = _reference_group(group)
        state["task"] = group[0]
        state["batch"] = 0
        values = original_evaluate(eval_args, model, data, input_columns, group)
        metrics[state["task"]] = values
        return values

    def capture_call(model, inputs, training=False, demo_args=None):
        output = original_call(model, inputs, training=training, demo_args=demo_args)
        if demo_args is not None:
            if not state["restored"]:
                restored = _verify_restored_weights(model, state["checkpoint_path"])
                state["restored"] = True
                print(
                    f"restored all {restored} original checkpoint weights",
                    flush=True,
                )

            outputs = {
                key: output[key]
                for key, column in model.input_columns.items()
                if column.get("is_sequence") and not column.get("demo_only", False)
            }
            captured.extend(
                _records_from_batch(
                    state["task"],
                    state["batch"],
                    outputs,
                    inputs["length"],
                    frozenset(
                        key
                        for key, column in model.input_columns.items()
                        if column.get("type") == "categorical"
                    ),
                )
            )
            state["batch"] += 1
            print(f"completed original evaluation batch {state['batch']}", flush=True)
        return output

    MFP.call = capture_call
    MFP.compile = compile_for_inference
    MFP.load_weights = restore_released_checkpoint
    reference_eval.evaluate = capture_evaluate
    tf32_settings = _configure_tensorflow_tf32(tf)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        job = Path(temporary)
        (job / "checkpoints").mkdir()
        run_args["data_dir"] = str(data_dir)
        (job / "args.json").write_text(json.dumps(run_args), encoding="utf-8")
        for source in (original_dir / "checkpoints").glob("best.ckpt*"):
            (job / "checkpoints" / source.name).symlink_to(source.resolve())
        sys.argv = [
            str(eval_path),
            "--job-dir",
            str(job),
            "--task_mode",
            str(settings["task_mode"]),
        ]
        reference_eval.main()
    result = _build_result(captured, metrics)
    result["tf32_settings"] = tf32_settings
    _write_result(args.output, result)


if __name__ == "__main__":
    _original_worker_main()
