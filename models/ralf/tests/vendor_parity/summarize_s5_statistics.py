"""Summarize paired CGL label score files for the RALF comparison table.

Welch p is computed with the Python standard library using the regularized
incomplete beta function for the two-sided Student-t tail. No p-value cutoff
is applied.

False-reject note from docs/training-reproduction.md:198: "At the three-seed
minimum, under a screening model that treats this package summary as one
independent draw from the distribution of original per-seed summaries, the
approximate false-reject rate is 13% (87% pass)."
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

METRICS = (
    "R_{shm} (vgg distance)",
    "alignment-LayoutGAN++",
    "occlusion",
    "overlap-LayoutGAN++",
    "overlay",
    "test_coverage_layout",
    "test_density_layout",
    "test_fid_layout",
    "test_precision_layout",
    "test_recall_layout",
    "underlay_effectiveness_loose",
    "underlay_effectiveness_strict",
    "unreadability",
    "utilization",
    "validity",
)
# The five-seed columns reproduce models/ralf/TRAINING.md's CGL label table.
ROOT = Path(__file__).resolve().parents[4]


def _beta_fraction(a: float, b: float, x: float) -> float:
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (1e-300 if abs(d) < 1e-300 else d)
    result = d
    for iteration in range(1, 201):
        m2 = 2 * iteration
        coefficient = iteration * (b - iteration) * x / ((qam + m2) * (a + m2))
        d = 1.0 + coefficient * d
        d = 1e-300 if abs(d) < 1e-300 else d
        c = 1.0 + coefficient / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        result *= d * c
        coefficient = -(a + iteration) * (qab + iteration) * x / ((a + m2) * (qap + m2))
        d = 1.0 + coefficient * d
        d = 1e-300 if abs(d) < 1e-300 else d
        c = 1.0 + coefficient / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        delta = d * c
        result *= delta
        if abs(delta - 1.0) <= 3e-14:
            return result
    raise ArithmeticError("regularized beta continued fraction did not converge")


def _regularized_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    factor = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return factor * _beta_fraction(a, b, x) / a
    return 1.0 - factor * _beta_fraction(b, a, 1.0 - x) / b


def welch_p(first: Sequence[float], second: Sequence[float]) -> float:
    """Return the two-sided unequal-variance t-test p-value."""
    if len(first) < 2 or len(second) < 2:
        raise ValueError("Welch comparison needs at least two seeds per system")
    first_mean = statistics.mean(first)
    second_mean = statistics.mean(second)
    first_term = statistics.variance(first) / len(first)
    second_term = statistics.variance(second) / len(second)
    combined = first_term + second_term
    if combined == 0.0:
        return 1.0 if first_mean == second_mean else 0.0
    degrees = combined**2 / (
        first_term**2 / (len(first) - 1) + second_term**2 / (len(second) - 1)
    )
    statistic = abs(first_mean - second_mean) / math.sqrt(combined)
    return _regularized_beta(degrees / (degrees + statistic**2), degrees / 2, 0.5)


def compare_scores(
    package: Mapping[str, Sequence[float]], vendor: Mapping[str, Sequence[float]]
) -> dict[str, object]:
    """Build the per-metric columns used by the recorded CGL label table."""
    if set(package) != set(METRICS) or set(vendor) != set(METRICS):
        raise ValueError("score files must contain the recorded 15 CGL metrics")
    rows: dict[str, object] = {}
    for metric in METRICS:
        package_values = tuple(package[metric])
        vendor_values = tuple(vendor[metric])
        if len(package_values) != 5 or len(vendor_values) != 5:
            raise ValueError("the comparison requires five scores per system")
        if not all(math.isfinite(value) for value in package_values + vendor_values):
            raise ValueError(f"metric {metric} contains a non-finite score")
        package_mean = statistics.mean(package_values)
        vendor_mean = statistics.mean(vendor_values)
        rows[metric] = {
            "package_seed_values": package_values,
            "vendor_seed_values": vendor_values,
            "package_mean": package_mean,
            "package_range": (min(package_values), max(package_values)),
            "vendor_mean": vendor_mean,
            "vendor_range": (min(vendor_values), max(vendor_values)),
            "package_mean_in_vendor_range": min(vendor_values)
            <= package_mean
            <= max(vendor_values),
            "vendor_mean_in_package_range": min(package_values)
            <= vendor_mean
            <= max(package_values),
            "welch_p": welch_p(package_values, vendor_values),
        }
    return rows


def _read_score(path: Path) -> dict[str, float]:
    import yaml

    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"score file is not a mapping: {path}")
    average = payload.get("average")
    test_scores = average.get("test") if isinstance(average, Mapping) else None
    if not isinstance(test_scores, Mapping):
        raise ValueError(f"score file has no average.test mapping: {path}")
    return {str(key): float(value) for key, value in test_scores.items()}


def _label_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        pass

    for name in ("RALF_CACHE_DIR", "RALF_DATA_ROOT"):
        value = os.environ.get(name)
        if value is not None:
            try:
                return (
                    f"${name}/{resolved.relative_to(Path(value).resolve()).as_posix()}"
                )
            except ValueError:
                continue

    raise ValueError(
        f"score path is outside the repository and configured data roots: {path}"
    )


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _format_values(values: Sequence[float]) -> str:
    return " / ".join(f"{value:.10f}" for value in values)


def _markdown(rows: Mapping[str, object]) -> str:
    lines = [
        "| Metric | Package seeds 1 / 2 / 3 / 4 / 5 | Vendor seeds 1 / 2 / 3 / 4 / 5 | Package mean [min, max] | Vendor mean [min, max] | Package mean in vendor range | Vendor mean in package range | Welch p |",
        "| --- | --- | --- | --- | --- | --- | --- | ---: |",
    ]
    for metric in METRICS:
        row = cast(Mapping[str, object], rows[metric])
        package_values = cast(Sequence[float], row["package_seed_values"])
        vendor_values = cast(Sequence[float], row["vendor_seed_values"])
        package_range = cast(Sequence[float], row["package_range"])
        vendor_range = cast(Sequence[float], row["vendor_range"])
        lines.append(
            "| `{}` | {} | {} | {:.10f} [{:.10f}, {:.10f}] | {:.10f} [{:.10f}, {:.10f}] | {} | {} | {:.10f} |".format(
                metric,
                _format_values(package_values),
                _format_values(vendor_values),
                row["package_mean"],
                package_range[0],
                package_range[1],
                row["vendor_mean"],
                vendor_range[0],
                vendor_range[1],
                "yes" if row["package_mean_in_vendor_range"] else "no",
                "yes" if row["vendor_mean_in_package_range"] else "no",
                row["welch_p"],
            )
        )
    return "\n".join(lines) + "\n"


def _smoke_scores() -> tuple[
    dict[str, tuple[float, ...]], dict[str, tuple[float, ...]]
]:
    package_values = cast(tuple[float, ...], (0.8, 0.9, 1.0, 1.1, 1.2))
    vendor_values = cast(tuple[float, ...], (0.7, 0.8, 0.9, 1.0, 1.1))
    package = {metric: package_values for metric in METRICS}
    vendor = {metric: vendor_values for metric in METRICS}
    return package, vendor


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-score", type=Path, action="append")
    parser.add_argument("--vendor-score", type=Path, action="append")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-smoke", action="store_true")
    args = parser.parse_args()
    if args.cpu_smoke:
        if args.package_score or args.vendor_score:
            parser.error("--cpu-smoke does not take score files")
    elif len(args.package_score or ()) != 5 or len(args.vendor_score or ()) != 5:
        parser.error("provide five --package-score and five --vendor-score paths")
    return args


def main() -> int:
    args = _parse_args()
    if args.cpu_smoke:
        package, vendor = _smoke_scores()
        inputs: dict[str, object] = {"run_kind": "cpu_smoke", "gate_eligible": False}
    else:
        package_paths = cast(list[Path], args.package_score)
        vendor_paths = cast(list[Path], args.vendor_score)
        package_rows = [_read_score(path) for path in package_paths]
        vendor_rows = [_read_score(path) for path in vendor_paths]
        package = {
            metric: tuple(row[metric] for row in package_rows) for metric in METRICS
        }
        vendor = {
            metric: tuple(row[metric] for row in vendor_rows) for metric in METRICS
        }
        inputs = {
            "run_kind": "comparison",
            "gate_eligible": True,
            "package_scores": [
                {"path": _label_path(path), "sha256": _digest(path)}
                for path in package_paths
            ],
            "vendor_scores": [
                {"path": _label_path(path), "sha256": _digest(path)}
                for path in vendor_paths
            ],
        }
    rows = compare_scores(package, vendor)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        **inputs,
        "metrics": rows,
        "welch_method": "two-sided unequal-variance t-test",
        "welch_implementation": (
            "standard-library statistics with regularized incomplete beta"
        ),
        "welch_interpretation": "reported descriptively; no pass threshold is applied",
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    markdown_path = args.output.with_suffix(".md")
    markdown_path.write_text(_markdown(rows), encoding="utf-8")
    print(json.dumps({"json": str(args.output), "markdown": str(markdown_path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
