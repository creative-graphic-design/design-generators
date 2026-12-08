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
from collections.abc import Iterable, Mapping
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


def _prediction_difference_distribution(
    package_values: list[np.ndarray], original_values: list[np.ndarray]
) -> dict[str, object]:
    package_array = np.concatenate(package_values).astype(np.float32, copy=False)
    original_array = np.concatenate(original_values).astype(np.float32, copy=False)
    if package_array.shape != original_array.shape:
        raise ValueError("continuous predictions must have matching numeric shapes")

    original_magnitude = np.abs(original_array).astype(np.float64)
    absolute = np.abs(
        package_array.astype(np.float64) - original_array.astype(np.float64)
    )
    relative = np.divide(
        absolute,
        original_magnitude,
        out=np.full_like(absolute, np.inf),
        where=original_magnitude != 0,
    )
    relative[(original_magnitude == 0) & (absolute == 0)] = 0.0
    # Ordered encodings make float32 ULP distance symmetric across operands.
    package_bits = package_array.view(np.uint32).copy()
    original_bits = original_array.view(np.uint32).copy()
    package_bits[package_array == 0] = 0
    original_bits[original_array == 0] = 0
    package_ordered = np.where(
        package_bits & np.uint32(0x80000000),
        ~package_bits + np.uint32(1),
        package_bits | np.uint32(0x80000000),
    ).astype(np.int64)
    original_ordered = np.where(
        original_bits & np.uint32(0x80000000),
        ~original_bits + np.uint32(1),
        original_bits | np.uint32(0x80000000),
    ).astype(np.int64)
    ulp = np.abs(package_ordered - original_ordered).astype(np.float64)
    quantile_names = ("p50", "p99", "p99.9", "max")

    def summarize(values: np.ndarray) -> dict[str, object]:
        ordered = np.sort(values)
        quantiles: list[float] = []
        for probability in (0.5, 0.99, 0.999, 1.0):
            rank = probability * (ordered.size - 1)
            lower = int(math.floor(rank))
            upper = int(math.ceil(rank))
            fraction = rank - lower
            low_value = float(ordered[lower])
            high_value = float(ordered[upper])
            if fraction == 0.0 or lower == upper:
                quantiles.append(low_value)
            elif math.isinf(high_value):
                quantiles.append(high_value)
            else:
                quantiles.append(low_value + (high_value - low_value) * fraction)

        summary = {
            name: value for name, value in zip(quantile_names, quantiles, strict=True)
        }
        return cast(dict[str, object], encode_metric_json(cast(JsonValue, summary)))

    return {
        "count": int(absolute.size),
        "absolute": summarize(absolute),
        "relative": summarize(relative),
        "float32_ulp": summarize(ulp),
    }


def _json_equal(left: object, right: object) -> bool:
    return json.dumps(
        left, sort_keys=True, separators=(",", ":"), allow_nan=False
    ) == json.dumps(right, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _continuous_metric_bounds(
    package_predictions: list[object],
    original_predictions: list[object],
    dataset_name: str,
    continuous_fields: Mapping[str, _ContinuousFieldSpec],
    package_metrics: Mapping[str, object],
    original_metrics: Mapping[str, object],
) -> dict[str, float]:
    package_records = _prediction_map(package_predictions, "package")
    original_records = _prediction_map(original_predictions, "original")
    if package_records.keys() != original_records.keys():
        raise ValueError("package and original prediction keys must match")

    pairs = (
        (key, package_records[key], original_records[key])
        for key in sorted(original_records)
    )
    return _continuous_metric_bounds_from_pairs(
        pairs,
        dataset_name,
        continuous_fields,
        package_metrics,
        original_metrics,
    )


def _continuous_metric_bounds_from_pairs(
    pairs: Iterable[
        tuple[tuple[str, int, int], Mapping[str, object], Mapping[str, object]]
    ],
    dataset_name: str,
    continuous_fields: Mapping[str, _ContinuousFieldSpec],
    package_metrics: Mapping[str, object],
    original_metrics: Mapping[str, object],
) -> dict[str, float]:
    package_metric_values = _metric_values(package_metrics)
    original_metric_values = _metric_values(original_metrics)
    if (
        not package_metric_values
        or package_metric_values.keys() != original_metric_values.keys()
    ):
        raise ValueError("metric key sets must match and be non-empty")

    task_fields = attribute_groups_for_dataset(dataset_name)
    metric_specs: dict[str, tuple[str, str, _ContinuousFieldSpec]] = {}
    for metric_key in package_metric_values:
        task, separator, field = metric_key.rpartition(".")
        if not separator or field not in continuous_fields:
            continue

        if task != "elem" and field not in task_fields.get(task, ()):
            continue

        metric_specs[metric_key] = (task, field, continuous_fields[field])

    bound_sums = dict.fromkeys(metric_specs, 0.0)
    bound_counts = dict.fromkeys(metric_specs, 0)
    for key, package_outputs, original_outputs in pairs:
        for metric_key, (task, field, spec) in metric_specs.items():
            if key[0] != task:
                continue

            if field not in original_outputs or field not in package_outputs:
                continue

            original_vectors = original_outputs[field]
            package_vectors = package_outputs[field]
            original_conditions = original_outputs[spec["condition_key"]]
            package_conditions = package_outputs[spec["condition_key"]]
            if package_conditions != original_conditions:
                raise ValueError(f"{metric_key} condition values differ")

            if (
                not isinstance(package_vectors, list)
                or not isinstance(original_vectors, list)
                or not isinstance(package_conditions, list)
                or not isinstance(original_conditions, list)
            ):
                raise ValueError(f"{metric_key} prediction values must be lists")

            for package_vector, original_vector, condition in zip(
                package_vectors, original_vectors, original_conditions, strict=True
            ):
                if condition not in spec["allowed_condition_ids"]:
                    continue

                package_array = np.asarray(package_vector, dtype=np.float64)
                original_array = np.asarray(original_vector, dtype=np.float64)
                if package_array.shape != (spec["width"],) or original_array.shape != (
                    spec["width"],
                ):
                    raise ValueError(f"{metric_key} vector width differs from its spec")

                original_norm = float(np.linalg.norm(original_array))
                if original_norm <= math.sqrt(REFERENCE_COSINE_SQUARED_NORM_EPSILON):
                    bound = 1.0
                else:
                    drift_norm = float(np.linalg.norm(package_array - original_array))
                    bound = min(1.0, drift_norm / original_norm)

                bound_sums[metric_key] += bound
                bound_counts[metric_key] += 1

    result: dict[str, float] = {}
    for metric_key, package_value in package_metric_values.items():
        if metric_key not in metric_specs:
            continue

        count = bound_counts[metric_key]
        if not count:
            if math.isfinite(package_value) or math.isfinite(
                original_metric_values[metric_key]
            ):
                raise ValueError(f"{metric_key} metric elements are empty")

            continue

        # Both evaluators average one equally weighted score for each selected vector.
        result[metric_key] = bound_sums[metric_key] / count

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
            "propagated_bound": continuous_bound,
            "bound": bound,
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

    pairs = (
        (key, package_records[key], original_records[key])
        for key in sorted(original_records)
    )
    return _compare_prediction_pairs(pairs, continuous_fields)


def _compare_prediction_pairs(
    pairs: Iterable[
        tuple[tuple[str, int, int], Mapping[str, object], Mapping[str, object]]
    ],
    continuous_fields: Mapping[str, _ContinuousFieldSpec] | None = None,
) -> dict[str, object]:
    field_results: dict[str, dict[str, object]] = {}
    mismatched: set[tuple[str, int, int]] = set()
    bitwise_equal = True
    continuous_values: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for key, package_outputs, original_outputs in pairs:
        if package_outputs.keys() != original_outputs.keys():
            raise ValueError(f"prediction fields differ for key {key}")

        for field, original_value in original_outputs.items():
            package_value = package_outputs[field]
            if field in (continuous_fields or {}):
                package_array = np.asarray(package_value, dtype=np.float32)
                original_array = np.asarray(original_value, dtype=np.float32)
                if package_array.shape != original_array.shape:
                    raise ValueError(
                        f"continuous predictions have different shapes for {key}.{field}"
                    )

                package_chunks, original_chunks = continuous_values.setdefault(
                    field, ([], [])
                )
                package_chunks.append(package_array.reshape(-1))
                original_chunks.append(original_array.reshape(-1))
            else:
                exact = _json_equal(package_value, original_value)
                bitwise_equal &= exact
                comparison = field_results.setdefault(
                    field, {"mode": "bitwise", "verdict": "pass"}
                )
                if not exact:
                    comparison["verdict"] = "fail"
                    mismatched.add(key)

    for field, (package_chunks, original_chunks) in continuous_values.items():
        field_results[field] = {
            "mode": "recorded",
            "distribution": _prediction_difference_distribution(
                package_chunks, original_chunks
            ),
        }

    return {
        "pairing_rule": "task,batch,row_within_batch",
        "mismatched_keys": [list(key) for key in sorted(mismatched)],
        "fields": field_results,
        "bitwise_fields_equal": bitwise_equal,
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

    tf32_settings = result.get("tf32_settings")
    expected_keys = (
        {"matmul_allow_tf32", "cudnn_allow_tf32"}
        if name == "package"
        else {"tensor_float_32_execution_enabled"}
    )
    if (
        not isinstance(tf32_settings, Mapping)
        or tf32_settings.keys() != expected_keys
        or any(value is not False for value in tf32_settings.values())
    ):
        raise ValueError(f"{name} TF32 settings must be explicitly disabled")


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
            cast(list[object], package["predictions"]),
            cast(list[object], original["predictions"]),
            dataset_name,
            continuous_fields,
            cast(Mapping[str, object], package["metrics"]),
            cast(Mapping[str, object], original["metrics"]),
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
                "tf32_settings": result["tf32_settings"],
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
            "tf32_settings": {
                name: result["tf32_settings"]
                for name, result in (("package", package), ("original", original))
            },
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
