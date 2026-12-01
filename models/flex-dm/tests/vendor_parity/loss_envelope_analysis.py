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

    matched_seeds = sorted(package_seeds)[:3]
    result = compare_three_seed_envelope(
        {
            index: original_epoch_values[seed]
            for index, seed in enumerate(matched_seeds)
        },
        {index: package_updates[seed] for index, seed in enumerate(matched_seeds)},
        dataset,
    )
    medians = {
        system: {
            seed: median(
                epoch_means(values, counts["updates_per_epoch"])
                if system == "package"
                else values
            )
            for seed, values in runs.items()
        }
        for system, runs in (
            ("original", original_epoch_values),
            ("package", package_updates),
        )
    }
    original_values = tuple(medians["original"].values())
    lower, upper = min(original_values), max(original_values)
    package_summary = median(list(medians["package"].values()))
    result["aligned_point_counts"] = {
        system: {seed: counts["epochs"] for seed in sorted(seeds)}
        for system, seeds in (("original", original_seeds), ("package", package_seeds))
    }
    result["original_run_medians"] = medians["original"]
    result["package_run_medians"] = medians["package"]
    result["a"] = lower
    result["b"] = upper
    result["w"] = upper - lower
    result["lower_bound"] = 2 * lower - upper
    result["upper_bound"] = 2 * upper - lower
    result["package_summary"] = package_summary
    result["passed"] = result["lower_bound"] <= package_summary <= result["upper_bound"]

    return result
