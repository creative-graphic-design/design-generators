"""Compare production loss streams against original-run envelopes."""

from __future__ import annotations

from math import isfinite
from statistics import median

from loss_envelope import (
    LossEnvelopeResult,
    compare_loss_envelope as compare_three_seed_envelope,
    epoch_means,
    required_counts,
)


def compare_loss_envelope(
    original_epoch_values: dict[int, list[float]],
    package_updates: dict[int, list[float]],
    dataset: str,
) -> LossEnvelopeResult:
    """Apply the production loss-envelope rule to three or more runs."""
    original_seeds = set(original_epoch_values)
    package_seeds = set(package_updates)
    if len(original_seeds) < 3 or len(package_seeds) < 3:
        raise ValueError("original and package runs each require at least three seeds")
    if not package_seeds.issubset(original_seeds):
        raise ValueError("each package seed must have a matching original run")

    counts = required_counts(dataset)
    for seed, values in original_epoch_values.items():
        if any(not isfinite(value) for value in values):
            raise ValueError("original epoch losses must be finite")
        if len(values) != counts["epochs"]:
            raise ValueError(
                f"{dataset} original seed {seed} must have {counts['epochs']} epoch losses"
            )

    if any(len(values) != counts["updates"] for values in package_updates.values()):
        raise ValueError(
            f"{dataset} package runs must have {counts['updates']} updates"
        )

    package_epoch_values = {
        seed: epoch_means(values, counts["updates_per_epoch"])
        for seed, values in package_updates.items()
    }
    if any(
        not isfinite(value)
        for values in package_epoch_values.values()
        for value in values
    ):
        raise ValueError("package epoch means must be finite")

    medians = {
        system: {seed: median(values) for seed, values in runs.items()}
        for system, runs in (
            ("original", original_epoch_values),
            ("package", package_epoch_values),
        )
    }
    if any(not isfinite(value) for runs in medians.values() for value in runs.values()):
        raise ValueError("per-run medians must be finite")

    original_values = tuple(medians["original"].values())
    a, b = min(original_values), max(original_values)
    width = b - a
    if not isfinite(width):
        raise ValueError("envelope width must be finite")

    lower_bound = a - width
    upper_bound = b + width
    if not isfinite(lower_bound) or not isfinite(upper_bound):
        raise ValueError("envelope bounds must be finite")

    package_summary = median(list(medians["package"].values()))
    if not isfinite(package_summary):
        raise ValueError("package summary must be finite")

    matched_seeds = sorted(package_seeds)[:3]
    result = compare_three_seed_envelope(
        {
            index: original_epoch_values[seed]
            for index, seed in enumerate(matched_seeds)
        },
        {index: package_updates[seed] for index, seed in enumerate(matched_seeds)},
        dataset,
    )
    result["aligned_point_counts"] = {
        system: {seed: counts["epochs"] for seed in sorted(seeds)}
        for system, seeds in (("original", original_seeds), ("package", package_seeds))
    }
    result["original_run_medians"] = medians["original"]
    result["package_run_medians"] = medians["package"]
    result["a"] = a
    result["b"] = b
    result["w"] = width
    result["lower_bound"] = lower_bound
    result["upper_bound"] = upper_bound
    result["package_summary"] = package_summary
    result["passed"] = result["lower_bound"] <= package_summary <= result["upper_bound"]

    return result
