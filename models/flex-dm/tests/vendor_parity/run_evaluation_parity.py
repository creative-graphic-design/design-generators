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
from typing import Protocol


class _Digest(Protocol):
    def update(self, data: bytes, /) -> None: ...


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
        elif isinstance(item, (int, float)) and math.isfinite(float(item)):
            flattened[name] = float(item)
        else:
            raise ValueError(f"metric {name} must be a finite number")
    return flattened


def _compare_metrics(
    package: Mapping[str, object], original: Mapping[str, object]
) -> tuple[dict[str, dict[str, object]], bool]:
    package_values = _metric_values(package)
    original_values = _metric_values(original)
    if not package_values or package_values.keys() != original_values.keys():
        raise ValueError("metric key sets must match and be non-empty")

    comparisons: dict[str, dict[str, object]] = {}
    passed = True
    for key, package_value in package_values.items():
        original_value = original_values[key]
        difference = abs(package_value - original_value)
        bound = 2 * math.ulp(max(abs(package_value), abs(original_value)))
        bitwise_equal = struct.pack("!d", package_value) == struct.pack(
            "!d", original_value
        )
        metric_passed = bitwise_equal or difference <= bound
        comparisons[key] = {
            "package": package_value,
            "original": original_value,
            "absolute_difference": difference,
            "two_ulp_bound": bound,
            "bitwise_equal": bitwise_equal,
            "verdict": "pass" if metric_passed else "fail",
        }
        passed &= metric_passed

    return comparisons, passed


def _write_predictions(path: Path, predictions: object) -> str:
    path.write_text(
        json.dumps(predictions, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    return sha256_path(path)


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
    metric_comparisons, metrics_pass = _compare_metrics(
        package["metrics"], original["metrics"]
    )
    predictions_equal = prediction_hashes["package"] == prediction_hashes["original"]
    return {
        "schema_version": 1,
        "weights": weights.name,
        "inputs": inputs.name,
        "settings": dict(settings),
        "source_commits": {"package": package_commit, "original": original_commit},
        "systems": {
            name: {
                "metrics": result["metrics"],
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
                "bitwise_equal": predictions_equal,
                "verdict": "pass" if predictions_equal else "fail",
            },
            "metrics": metric_comparisons,
            "counts": {
                "prediction_counts_equal": package["prediction_count"]
                == original["prediction_count"],
                "out_of_bounds_counts_equal": package["out_of_bounds_count"]
                == original["out_of_bounds_count"],
            },
            "verdict": "pass"
            if predictions_equal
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
    return json.loads(output.read_text(encoding="utf-8"))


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
        or settings.get("task_mode") not in {"elem", "all_feat"}
        or settings.get("seed") != 0
    ):
        parser.error("settings must use task_mode elem/all_feat and seed 0")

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
    args.artifact.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    if artifact["comparisons"]["verdict"] == "fail":
        print(f"evaluation parity failed; see {args.artifact}", file=sys.stderr)
        return 1
    print(args.artifact)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
