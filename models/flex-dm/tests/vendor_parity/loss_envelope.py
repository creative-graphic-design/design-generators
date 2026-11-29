"""Pure helpers for production loss-envelope evidence."""

from __future__ import annotations

from math import isfinite
from statistics import median
from typing import TypedDict

_REQUIRED_COUNTS = {"crello": (21, 1533), "rico": (9, 1584)}
MINIMUM_DECISION_UPDATES = 1500


class LossEnvelopeResult(TypedDict):
    required_epochs: int
    required_updates: int
    updates_per_epoch: int
    aligned_points_per_run: int
    aligned_point_counts: dict[str, dict[int, int]]
    aligned_optimizer_updates: list[int]
    original_run_medians: dict[int, float]
    package_run_medians: dict[int, float]
    a: float
    b: float
    w: float
    lower_bound: float
    upper_bound: float
    package_summary: float
    passed: bool


def required_counts(dataset: str) -> dict[str, int]:
    """Return the protocol update and epoch counts for one dataset."""
    try:
        epochs, updates = _REQUIRED_COUNTS[dataset]
    except KeyError as error:
        raise ValueError(f"unsupported dataset: {dataset}") from error
    if updates < MINIMUM_DECISION_UPDATES or updates % epochs:
        raise RuntimeError("dataset decision counts violate the minimum or epoch rule")

    return {
        "epochs": epochs,
        "updates": updates,
        "updates_per_epoch": updates // epochs,
    }


def decision_eligible(dataset: str, updates: int) -> bool:
    """Reject incomplete decision intervals and mark shorter runs as pilots."""
    if updates < 1:
        raise ValueError("updates must be positive")
    required = required_counts(dataset)["updates"]
    if updates >= MINIMUM_DECISION_UPDATES and updates != required:
        raise ValueError(
            f"decision runs require exactly {required} updates for {dataset}"
        )

    return updates == required


def assert_batch_ids(expected: list[int], received: list[int], update: int) -> None:
    """Fail when one optimizer update consumes a different sample batch."""
    if received != expected:
        raise AssertionError(
            f"batch IDs differ at optimizer update {update}: "
            f"expected {expected[:8]}, received {received[:8]}"
        )


def epoch_means(values: list[float], updates_per_epoch: int) -> list[float]:
    """Return Keras-style epoch means for complete, equal-sized batch epochs."""
    if updates_per_epoch < 1:
        raise ValueError("updates_per_epoch must be positive")
    if not values or len(values) % updates_per_epoch:
        raise ValueError("loss values must contain complete epochs")
    if any(not isfinite(value) for value in values):
        raise ValueError("loss values must be finite")

    return [
        sum(values[start : start + updates_per_epoch]) / updates_per_epoch
        for start in range(0, len(values), updates_per_epoch)
    ]


def compare_loss_envelope(
    original_epoch_values: dict[int, list[float]],
    package_updates: dict[int, list[float]],
    dataset: str,
) -> LossEnvelopeResult:
    """Apply the full-count production loss-envelope rule to three or more runs."""
    original_seeds = set(original_epoch_values)
    package_seeds = set(package_updates)
    if len(original_seeds) < 3 or len(package_seeds) < 3:
        raise ValueError("original and package runs each require at least three seeds")
    if not package_seeds.issubset(original_seeds):
        raise ValueError("each package seed must have a matching original run")

    counts = required_counts(dataset)
    for seed in original_seeds:
        if any(not isfinite(value) for value in original_epoch_values[seed]):
            raise ValueError("original epoch losses must be finite")
        if len(original_epoch_values[seed]) != counts["epochs"]:
            raise ValueError(
                f"{dataset} original seed {seed} must have {counts['epochs']} epoch losses"
            )
    for seed in package_seeds:
        if any(not isfinite(value) for value in package_updates[seed]):
            raise ValueError("package update losses must be finite")
        if len(package_updates[seed]) != counts["updates"]:
            raise ValueError(
                f"{dataset} package seed {seed} must have {counts['updates']} updates"
            )

    original_medians = {
        seed: median(values) for seed, values in original_epoch_values.items()
    }
    package_medians = {
        seed: median(epoch_means(values, counts["updates_per_epoch"]))
        for seed, values in package_updates.items()
    }
    a = min(original_medians.values())
    b = max(original_medians.values())
    width = b - a
    lower_bound = a - width
    upper_bound = b + width
    package_summary = median(list(package_medians.values()))
    epoch_count = counts["epochs"]

    return {
        "required_epochs": epoch_count,
        "required_updates": counts["updates"],
        "updates_per_epoch": counts["updates_per_epoch"],
        "aligned_points_per_run": epoch_count,
        "aligned_point_counts": {
            "original": {seed: epoch_count for seed in sorted(original_seeds)},
            "package": {seed: epoch_count for seed in sorted(package_seeds)},
        },
        "aligned_optimizer_updates": [
            counts["updates_per_epoch"] * epoch for epoch in range(1, epoch_count + 1)
        ],
        "original_run_medians": original_medians,
        "package_run_medians": package_medians,
        "a": a,
        "b": b,
        "w": width,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "package_summary": package_summary,
        "passed": lower_bound <= package_summary <= upper_bound,
    }
