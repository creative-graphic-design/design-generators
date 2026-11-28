"""Focused checks for production loss-envelope helpers."""

from pathlib import Path
from runpy import run_path

import pytest


def _helpers():
    return run_path(str(Path(__file__).with_name("loss_envelope.py")))


def test_epoch_means_match_running_mean_over_each_epoch() -> None:
    epoch_means = _helpers()["epoch_means"]

    assert epoch_means([1.0, 3.0, 4.0, 8.0], 2) == [2.0, 6.0]


def test_epoch_means_reject_partial_epochs() -> None:
    epoch_means = _helpers()["epoch_means"]

    with pytest.raises(ValueError, match="complete epochs"):
        epoch_means([1.0, 3.0, 4.0], 2)


def test_batch_id_check_fails_closed_on_reordering() -> None:
    assert_batch_ids = _helpers()["assert_batch_ids"]

    with pytest.raises(AssertionError, match="optimizer update 2"):
        assert_batch_ids([4, 5, 6], [4, 6, 5], 2)


def test_envelope_reports_epoch_points_and_uses_inclusive_bounds() -> None:
    compare_loss_envelope = _helpers()["compare_loss_envelope"]
    original_epoch_values = {
        seed: [float(seed + epoch) for epoch in range(2)] for seed in range(3)
    }
    package = {seed: [float(seed + update) for update in range(4)] for seed in range(3)}

    result = compare_loss_envelope(original_epoch_values, package, 2)

    assert result["aligned_points_per_run"] == 2
    assert result["passed"] is True


def test_envelope_rejects_unmatched_seed_sets() -> None:
    compare_loss_envelope = _helpers()["compare_loss_envelope"]

    with pytest.raises(ValueError, match="matched seeds"):
        compare_loss_envelope({0: [1.0], 1: [1.0], 2: [1.0]}, {0: [1.0]}, 1)


def test_envelope_uses_original_epoch_logger_values_directly() -> None:
    compare_loss_envelope = _helpers()["compare_loss_envelope"]
    original_epoch_values = {seed: [float(seed), float(seed + 1)] for seed in range(3)}
    package = {
        seed: [float(seed), float(seed + 1), float(seed + 1), float(seed + 2)]
        for seed in range(3)
    }

    result = compare_loss_envelope(original_epoch_values, package, 2)

    assert result["original_run_medians"] == {0: 0.5, 1: 1.5, 2: 2.5}
    assert result["aligned_points_per_run"] == 2
