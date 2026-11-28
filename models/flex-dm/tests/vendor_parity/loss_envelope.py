"""Pure helpers for production loss-envelope evidence."""

from __future__ import annotations

from statistics import median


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

    return [
        sum(values[start : start + updates_per_epoch]) / updates_per_epoch
        for start in range(0, len(values), updates_per_epoch)
    ]


def compare_loss_envelope(
    original_epoch_values: dict[int, list[float]],
    package_updates: dict[int, list[float]],
    updates_per_epoch: int,
) -> dict[str, float | int | bool | dict[int, float]]:
    """Apply the training protocol's three-seed, one-range loss envelope."""
    seeds = {0, 1, 2}
    if set(original_epoch_values) != seeds or set(package_updates) != seeds:
        raise ValueError("original and package runs must use matched seeds 0, 1, and 2")

    original_medians = {
        seed: median(values) for seed, values in original_epoch_values.items()
    }
    package_medians = {
        seed: median(epoch_means(values, updates_per_epoch))
        for seed, values in package_updates.items()
    }
    point_counts = {len(values) for values in original_epoch_values.values()}
    point_counts.update(
        len(epoch_means(values, updates_per_epoch))
        for values in package_updates.values()
    )
    update_counts = {len(values) for values in package_updates.values()}
    if len(point_counts) != 1 or len(update_counts) != 1:
        raise ValueError("all runs must contain the same aligned update interval")

    low = min(original_medians.values())
    high = max(original_medians.values())
    width = high - low
    package_summary = median(list(package_medians.values()))
    return {
        "aligned_points_per_run": point_counts.pop(),
        "original_run_medians": original_medians,
        "package_run_medians": package_medians,
        "original_low": low,
        "original_high": high,
        "original_width": width,
        "expanded_low": low - width,
        "expanded_high": high + width,
        "package_summary": package_summary,
        "passed": low - width <= package_summary <= high + width,
    }
