"""Compare production loss streams against original-run envelopes."""

from __future__ import annotations

from statistics import median

from math import isfinite

from loss_envelope import (
    LossEnvelopeResult,
    compare_loss_envelope as compare_three_seed_envelope,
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
    if package_seeds != {0, 1, 2}:
        raise ValueError("package runs must use seeds 0, 1, and 2")
    if not package_seeds.issubset(original_seeds):
        raise ValueError("each package seed must have a matching original run")

    counts = required_counts(dataset)
    for seed in original_seeds - package_seeds:
        if any(not isfinite(value) for value in original_epoch_values[seed]):
            raise ValueError("original epoch losses must be finite")
        if len(original_epoch_values[seed]) != counts["epochs"]:
            raise ValueError(
                f"{dataset} original seed {seed} must have {counts['epochs']} epoch losses"
            )
    result = compare_three_seed_envelope(
        {seed: original_epoch_values[seed] for seed in package_seeds},
        package_updates,
        dataset,
    )
    original_medians = {
        seed: median(values) for seed, values in original_epoch_values.items()
    }
    a = min(original_medians.values())
    b = max(original_medians.values())
    width = b - a
    lower_bound = a - width
    upper_bound = b + width
    result.update(
        {
            "aligned_point_counts": {
                "original": {seed: counts["epochs"] for seed in sorted(original_seeds)},
                "package": {seed: counts["epochs"] for seed in sorted(package_seeds)},
            },
            "original_run_medians": original_medians,
            "a": a,
            "b": b,
            "w": width,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "passed": lower_bound <= result["package_summary"] <= upper_bound,
        }
    )

    return result
