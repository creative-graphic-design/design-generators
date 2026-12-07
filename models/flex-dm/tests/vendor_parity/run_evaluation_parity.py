"""Run evaluation adapters that write predictions, metrics, counts, and frame JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shlex
import struct
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol, TypedDict, cast

import yaml
import numpy as np

from flex_dm.data_specs import (
    CRELLO_MODEL_TYPE_VOCABULARY,
    attribute_groups_for_dataset,
)
from flex_dm.evaluation import (
    JsonValue,
    REFERENCE_COSINE_SQUARED_NORM_EPSILON,
    decode_metric_json,
    encode_metric_json,
    validate_finite_prediction_values,
)


class _Digest(Protocol):
    def update(self, data: bytes, /) -> None: ...


class _ContinuousFieldSpec(TypedDict):
    width: int
    condition_key: str
    allowed_condition_ids: tuple[int, ...]


# This is the checked Crello forward bound in models/flex-dm/README.md:143-152.
CONTINUOUS_PREDICTION_ATOL = 1.1e-5


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    if path.is_dir():
        for item in sorted(path.rglob("*")):
            if item.is_file():
                digest.update(item.relative_to(path).as_posix().encode())
                digest.update(b"\0")
                digest.update(item.stat().st_size.to_bytes(8, "big"))
                _update_digest(digest, item)
        return digest.hexdigest()

    _update_digest(digest, path)
    return digest.hexdigest()


def _update_digest(digest: _Digest, path: Path) -> None:
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)


def _metric_values(value: Mapping[str, object], prefix: str = "") -> dict[str, float]:
    flattened: dict[str, float] = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(item, Mapping):
            flattened.update(_metric_values(item, name))
        elif isinstance(item, (int, float)) and not isinstance(item, bool):
            flattened[name] = float(item)
        else:
            raise ValueError(f"metric {name} must be a number")
    return flattened


def _same_non_finite_class(left: float, right: float) -> bool:
    if math.isnan(left):
        return math.isnan(right)

    return left == right


def _continuous_field_specs(
    dataset_name: str,
    input_columns: Mapping[str, Mapping[str, object]] | None = None,
) -> dict[str, _ContinuousFieldSpec]:
    parts = "vendor", "flex-dm", "src", "mfp", "mfp", "data"
    path = Path(__file__).resolve().parents[4].joinpath(*parts)
    columns = yaml.safe_load(
        (path / f"{dataset_name}-spec.yml").read_text(encoding="utf-8")
    )["columns"]
    fields: dict[str, _ContinuousFieldSpec] = {}
    for name, column in columns.items():
        if (
            not str(column.get("dtype", "")).startswith("float")
            or "discretize" in column
        ):
            continue

        condition = column["loss_condition"]
        allowed = tuple(
            i
            for i, label in enumerate(CRELLO_MODEL_TYPE_VOCABULARY)
            if label in condition["values"]
        )
        fields[name] = {
            "width": math.prod(column.get("shape", (1,))),
            "condition_key": condition["key"],
            "allowed_condition_ids": allowed,
        }
        if input_columns is not None:
            actual = input_columns[name]["loss_condition"]
            if (
                actual["key"] != condition["key"]
                or tuple(i for i, yes in enumerate(actual["mask"]) if yes) != allowed
            ):
                raise ValueError(
                    f"{dataset_name}.{name} loss condition differs from spec"
                )

    return fields


def _max_absolute_difference(package: object, original: object) -> float:
    package_array, original_array = np.asarray(package), np.asarray(original)
    if (
        package_array.shape != original_array.shape
        or not np.issubdtype(package_array.dtype, np.number)
        or not np.issubdtype(original_array.dtype, np.number)
    ):
        raise ValueError("continuous predictions must have matching numeric shapes")

    return float(np.max(np.abs(package_array - original_array), initial=0.0))


def _json_equal(left: object, right: object) -> bool:
    return json.dumps(
        left, sort_keys=True, separators=(",", ":"), allow_nan=False
    ) == json.dumps(right, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _selected_vectors(
    records: Mapping[tuple[str, int, int], Mapping[str, object]],
    task: str,
    field: str,
    spec: _ContinuousFieldSpec,
) -> list[list[object]]:
    selected = [
        vector
        for key, outputs in records.items()
        if key[0] == task
        for vector, condition in (
            zip(outputs[field], outputs[spec["condition_key"]], strict=True)
        )
        if condition in spec["allowed_condition_ids"]
    ]
    if any(len(vector) != spec["width"] for vector in selected):
        raise ValueError(f"{task}.{field} vector width differs from its spec")

    return selected


def _continuous_metric_bounds(
    original_predictions: list[object],
    dataset_name: str,
    continuous_fields: Mapping[str, _ContinuousFieldSpec],
) -> dict[str, float]:
    original_records = _prediction_map(original_predictions, "original")
    result: dict[str, float] = {}
    for task, field in (
        (task, field)
        for task, fields in attribute_groups_for_dataset(dataset_name).items()
        for field in fields
        if field in continuous_fields
    ):
        spec = continuous_fields[field]
        original_vectors = _selected_vectors(original_records, task, field, spec)
        if not original_vectors:
            raise ValueError(f"{task}.{field} metric elements are empty")

        # Original LossLayer and package score_batch average the same unit weights.
        radius = CONTINUOUS_PREDICTION_ATOL * math.sqrt(spec["width"])
        bounds = [
            min(1.0, radius / norm)
            if (norm := math.sqrt(sum(float(v) ** 2 for v in vector)))
            >= math.sqrt(REFERENCE_COSINE_SQUARED_NORM_EPSILON)
            else 1.0
            for vector in original_vectors
        ]
        result[f"{task}.{field}"] = sum(bounds) / len(bounds)

    return result


def _compare_metrics(
    package: Mapping[str, object],
    original: Mapping[str, object],
    continuous_bounds: Mapping[str, float] | None = None,
) -> tuple[dict[str, dict[str, object]], bool]:
    package_values = _metric_values(package)
    original_values = _metric_values(original)
    if not package_values or package_values.keys() != original_values.keys():
        raise ValueError("metric key sets must match and be non-empty")

    comparisons: dict[str, dict[str, object]] = {}
    passed = True
    for key, package_value in package_values.items():
        original_value = original_values[key]
        package_finite = math.isfinite(package_value)
        original_finite = math.isfinite(original_value)
        undefined = math.isnan(package_value) or math.isnan(original_value)
        non_finite = not package_finite or not original_finite

        continuous_bound = (continuous_bounds or {}).get(key)
        if package_finite and original_finite:
            raw_difference = abs(package_value - original_value)
            difference = raw_difference if math.isfinite(raw_difference) else None
            two_ulp_bound = 2 * math.ulp(max(abs(package_value), abs(original_value)))
            bitwise_equal = struct.pack("!d", package_value) == struct.pack(
                "!d", original_value
            )
            bound = (
                continuous_bound + two_ulp_bound
                if continuous_bound is not None
                else two_ulp_bound
            )
            metric_passed = bitwise_equal or raw_difference <= bound
        else:
            difference = None
            bound = None
            bitwise_equal = False
            metric_passed = (
                not package_finite
                and not original_finite
                and _same_non_finite_class(package_value, original_value)
            )

        comparisons[key] = {
            "package": encode_metric_json(package_value),
            "original": encode_metric_json(original_value),
            "mode": "tolerance" if continuous_bound is not None else "two_ulp",
            "absolute_difference": difference,
            "maximum_absolute_difference": difference,
            "two_ulp_bound": two_ulp_bound
            if package_finite and original_finite
            else None,
            "tolerance": bound,
            "bitwise_equal": bitwise_equal,
            "undefined": undefined,
            "non_finite": non_finite,
            "verdict": "pass" if metric_passed else "fail",
        }
        passed &= metric_passed

    return comparisons, passed


def _write_predictions(path: Path, predictions: object) -> str:
    validate_finite_prediction_values(cast(JsonValue, predictions))
    path.write_text(
        json.dumps(predictions, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    return sha256_path(path)


def _prediction_map(
    predictions: list[object], name: str
) -> dict[tuple[str, int, int], Mapping[str, object]]:
    records: dict[tuple[str, int, int], Mapping[str, object]] = {}
    for record in predictions:
        if not isinstance(record, Mapping):
            raise ValueError(f"{name} prediction record must be a mapping")

        task, batch, row, outputs = (
            record.get("task"),
            record.get("batch"),
            record.get("row"),
            record.get("predictions"),
        )
        if (
            not isinstance(task, str)
            or isinstance(batch, bool)
            or not isinstance(batch, int)
            or isinstance(row, bool)
            or not isinstance(row, int)
            or not isinstance(outputs, Mapping)
        ):
            raise ValueError(f"{name} prediction record has an invalid key or value")

        key = (task, batch, row)
        if key in records:
            raise ValueError(f"{name} has duplicate prediction key {key}")

        records[key] = outputs

    return records


def _compare_predictions(
    package: list[object],
    original: list[object],
    continuous_fields: Mapping[str, _ContinuousFieldSpec] | None = None,
) -> dict[str, object]:
    package_records = _prediction_map(package, "package")
    original_records = _prediction_map(original, "original")
    missing = sorted(original_records.keys() - package_records.keys())
    extra = sorted(package_records.keys() - original_records.keys())
    if missing:
        raise ValueError(f"package is missing prediction key {missing[0]}")

    if extra:
        raise ValueError(f"package has extra prediction key {extra[0]}")

    field_results: dict[str, dict[str, object]] = {}
    mismatched: set[tuple[str, int, int]] = set()
    bitwise_equal = True
    for key, original_outputs in original_records.items():
        package_outputs = package_records[key]
        if package_outputs.keys() != original_outputs.keys():
            raise ValueError(f"prediction fields differ for key {key}")

        for field, original_value in original_outputs.items():
            package_value = package_outputs[field]
            exact = _json_equal(package_value, original_value)
            bitwise_equal &= exact
            if field in (continuous_fields or {}):
                maximum = _max_absolute_difference(package_value, original_value)
                comparison = field_results.setdefault(
                    field,
                    {
                        "mode": "tolerance",
                        "atol": CONTINUOUS_PREDICTION_ATOL,
                        "rtol": 0.0,
                        "maximum_absolute_difference": 0.0,
                        "verdict": "pass",
                    },
                )
                comparison["maximum_absolute_difference"] = max(
                    float(comparison["maximum_absolute_difference"]), maximum
                )
                field_passed = maximum <= CONTINUOUS_PREDICTION_ATOL
            else:
                comparison = field_results.setdefault(
                    field, {"mode": "bitwise", "verdict": "pass"}
                )
                field_passed = exact

            if not field_passed:
                comparison["verdict"] = "fail"
                mismatched.add(key)

    return {
        "pairing_rule": "task,batch,row_within_batch",
        "mismatched_keys": [list(key) for key in sorted(mismatched)],
        "fields": field_results,
        "bitwise_equal": bitwise_equal,
        "verdict": "pass" if not mismatched else "fail",
    }


def _validate_system(result: Mapping[str, object], name: str) -> None:
    predictions = result.get("predictions")
    if not isinstance(predictions, list):
        raise ValueError(f"{name} predictions must be a list")
    count = result.get("prediction_count")
    out_of_bounds = result.get("out_of_bounds_count")
    if (
        isinstance(count, bool)
        or not isinstance(count, int)
        or count != len(predictions)
        or isinstance(out_of_bounds, bool)
        or not isinstance(out_of_bounds, int)
    ):
        raise ValueError(f"{name} prediction counts do not match predictions")
    if not 0 <= out_of_bounds <= count:
        raise ValueError(f"{name} out-of-bounds count is invalid")
    if result.get("prediction_frame") != "original_input":
        raise ValueError(f"{name} predictions must use the original input frame")
    if not isinstance(result.get("metrics"), Mapping):
        raise ValueError(f"{name} metrics must be a mapping")


def build_artifact(
    weights: Path,
    inputs: Path,
    settings: Mapping[str, object],
    package_commit: str,
    original_commit: str,
    package: Mapping[str, object],
    original: Mapping[str, object],
    *,
    artifact_dir: Path | None = None,
    prediction_prefix: str = "evaluation",
) -> dict[str, object]:
    _validate_system(package, "package")
    _validate_system(original, "original")
    output_dir = artifact_dir or weights.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_paths = {
        "package": output_dir / f"{prediction_prefix}-package-predictions.json",
        "original": output_dir / f"{prediction_prefix}-original-predictions.json",
    }
    prediction_hashes = {
        name: _write_predictions(prediction_paths[name], result["predictions"])
        for name, result in (("package", package), ("original", original))
    }
    dataset_name = cast(str, settings["dataset_name"])
    config_path = weights / "package" / "config.json"
    columns = (
        json.loads(config_path.read_text(encoding="utf-8"))["input_columns"]
        if config_path.is_file()
        else None
    )
    continuous_fields = _continuous_field_specs(dataset_name, columns)
    continuous_bounds = (
        _continuous_metric_bounds(
            cast(list[object], original["predictions"]), dataset_name, continuous_fields
        )
        if continuous_fields
        else {}
    )
    metric_comparisons, metrics_pass = _compare_metrics(
        package["metrics"], original["metrics"], continuous_bounds
    )
    prediction_comparison = _compare_predictions(
        cast(list[object], package["predictions"]),
        cast(list[object], original["predictions"]),
        continuous_fields,
    )
    predictions_pass = prediction_comparison["verdict"] == "pass"
    return {
        "schema_version": 1,
        "weights": weights.name,
        "inputs": inputs.name,
        "settings": dict(settings),
        "source_commits": {"package": package_commit, "original": original_commit},
        "systems": {
            name: {
                "metrics": encode_metric_json(cast(JsonValue, result["metrics"])),
                "prediction_count": result["prediction_count"],
                "out_of_bounds_count": result["out_of_bounds_count"],
                "prediction_frame": result["prediction_frame"],
            }
            for name, result in (("package", package), ("original", original))
        },
        "prediction_files": {
            name: {"path": path.name, "sha256": prediction_hashes[name]}
            for name, path in prediction_paths.items()
        },
        "sha256": {
            "weights": sha256_path(weights),
            "inputs": sha256_path(inputs),
            "package_predictions": prediction_hashes["package"],
            "original_predictions": prediction_hashes["original"],
        },
        "comparisons": {
            "predictions": {
                **prediction_comparison,
            },
            "metrics": metric_comparisons,
            "counts": {
                "prediction_counts_equal": package["prediction_count"]
                == original["prediction_count"],
                "out_of_bounds_counts_equal": package["out_of_bounds_count"]
                == original["out_of_bounds_count"],
            },
            "verdict": "pass"
            if predictions_pass
            and metrics_pass
            and package["prediction_count"] == original["prediction_count"]
            and package["out_of_bounds_count"] == original["out_of_bounds_count"]
            else "fail",
        },
    }


def _run_adapter(
    command: str, values: Mapping[str, str], output: Path
) -> dict[str, object]:
    required = ("{weights}", "{inputs}", "{settings}", "{output}")
    if not all(token in command for token in required):
        raise ValueError("adapter command must consume all shared argument tokens")
    substitutions = {**values, "output": str(output)}
    argv = [part.format_map(substitutions) for part in shlex.split(command)]
    completed = subprocess.run(argv, check=False, capture_output=True, text=True)
    if completed.returncode:
        raise RuntimeError(
            f"adapter exited {completed.returncode}: {completed.stderr.strip()}"
        )
    result = json.loads(output.read_text(encoding="utf-8"))
    if not isinstance(result, dict) or not isinstance(result.get("metrics"), dict):
        raise ValueError("adapter output must include a metric mapping")

    result["metrics"] = decode_metric_json(cast(JsonValue, result["metrics"]))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--settings", required=True, help="JSON evaluator settings")
    parser.add_argument("--package-source-commit", required=True)
    parser.add_argument("--original-source-commit", required=True)
    parser.add_argument("--package-command", required=True)
    parser.add_argument("--original-command", required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    args = parser.parse_args()
    if not args.weights.exists() or not args.inputs.exists():
        parser.error("weights and inputs must exist")
    settings = json.loads(args.settings)
    if (
        not isinstance(settings, dict)
        or settings.get("dataset_name") not in {"crello", "rico"}
        or settings.get("task_mode") not in {"elem", "pos", "all_feat"}
        or settings.get("seed") != 0
    ):
        parser.error("settings must use task_mode elem/pos/all_feat and seed 0")

    values = {
        "weights": str(args.weights.resolve()),
        "inputs": str(args.inputs.resolve()),
        "settings": json.dumps(settings, sort_keys=True, separators=(",", ":")),
    }
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.artifact.parent) as temporary:
        package = _run_adapter(
            args.package_command, values, Path(temporary) / "package.json"
        )
        original = _run_adapter(
            args.original_command, values, Path(temporary) / "original.json"
        )
    artifact = build_artifact(
        args.weights,
        args.inputs,
        settings,
        args.package_source_commit,
        args.original_source_commit,
        package,
        original,
        artifact_dir=args.artifact.parent,
        prediction_prefix=args.artifact.stem,
    )
    args.artifact.write_text(
        json.dumps(artifact, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    if artifact["comparisons"]["verdict"] == "fail":
        print(f"evaluation parity failed; see {args.artifact}", file=sys.stderr)
        return 1
    print(args.artifact)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
