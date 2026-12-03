import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import cast

JsonValue = bool | float | int | str | None | list["JsonValue"] | dict[str, "JsonValue"]


def _read_settings(value: str) -> dict[str, object]:
    settings = json.loads(value)
    if (
        not isinstance(settings, dict)
        or settings.get("dataset_name") not in {"crello", "rico"}
        or settings.get("task_mode") not in {"elem", "all_feat"}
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
        records.append({"task": task, "batch": batch, "predictions": predictions})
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


def _arguments(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--settings", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def package_main() -> None:
    parser = _arguments(__doc__ or "Package evaluation adapter")
    args = parser.parse_args()
    settings = _read_settings(args.settings)
    checkpoint = args.weights / "package"
    if not checkpoint.is_dir() or not args.inputs.is_dir():
        parser.error("weights must contain package/ and inputs must be a directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        prediction_path = Path(temporary) / "predictions.json"
        completed = subprocess.run(
            [
                os.environ.get("FLEX_DM_EVALUATE", "flex-dm-evaluate"),
                "--checkpoint",
                str(checkpoint),
                "--asset-dir",
                str(args.inputs),
                "--dataset-name",
                str(settings["dataset_name"]),
                "--task-mode",
                str(settings["task_mode"]),
                "--device",
                str(settings.get("device", "cpu")),
                "--seed",
                "0",
                "--prediction-output",
                str(prediction_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        batches = json.loads(prediction_path.read_text(encoding="utf-8"))
    metrics = cast(Mapping[str, object], json.loads(completed.stdout))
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
    args.output.write_text(json.dumps(result, allow_nan=False) + "\n", encoding="utf-8")


def original_main() -> None:
    parser = _arguments(__doc__ or "Original evaluation adapter")
    args = parser.parse_args()
    original_args = args.weights / "original" / "args.json"
    if not original_args.is_file() or not args.inputs.is_dir():
        parser.error("original/args.json and inputs directory are required")
    reference_python = os.environ.get("FLEX_DM_REFERENCE_PYTHON")
    if not reference_python:
        parser.error("FLEX_DM_REFERENCE_PYTHON must name the TensorFlow parity Python")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            reference_python,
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
    data_dir = args.inputs / "data" / str(settings["dataset_name"])
    root = Path(__file__).resolve().parents[4]
    vendor = root / "vendor" / "flex-dm"
    sys.path[:0] = [str(vendor / "src"), str(vendor)]

    import importlib.util
    from mfp.models.mfp import MFP

    eval_path = vendor / "eval.py"
    spec = importlib.util.spec_from_file_location("flex_dm_reference_eval", eval_path)
    assert spec is not None and spec.loader is not None
    reference_eval = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference_eval)
    original_call = MFP.call
    original_evaluate = reference_eval.evaluate
    captured: list[dict[str, object]] = []
    metrics: dict[str, object] = {}
    state = {"task": str(settings["task_mode"]), "batch": 0}

    def capture_evaluate(eval_args, model, data, input_columns, group):
        state["task"] = group[0] if group else str(settings["task_mode"])
        state["batch"] = 0
        values = original_evaluate(eval_args, model, data, input_columns, group)
        metrics[state["task"]] = values
        return values

    def capture_call(model, inputs, training=False, demo_args=None):
        output = original_call(model, inputs, training=training, demo_args=demo_args)
        if demo_args is not None:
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
        return output

    MFP.call = capture_call
    reference_eval.evaluate = capture_evaluate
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
    args.output.write_text(json.dumps(result, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    _original_worker_main()
