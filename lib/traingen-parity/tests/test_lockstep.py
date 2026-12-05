import subprocess
import sys

import pytest

from traingen_parity.lockstep import (
    InvalidEvidenceError,
    evaluate_lockstep,
    median_discrepancy,
    relative_loss_discrepancies,
    upper_tail_rank,
)


def _trace(values: list[float]) -> list[tuple[int, float, float]]:
    return [(step, 1.0, 1.0 + value) for step, value in enumerate(values, 1)]


def _ensemble(cross: list[float], noise: list[list[float]] | None = None):
    noise = noise or [[0.0] * 300 for _ in range(19)]
    traces = [(member, _trace(values)) for member, values in enumerate(noise, 1)]
    return evaluate_lockstep(_trace(cross), traces)


def test_scoring_rank_ties_and_boundaries() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, traingen_parity.lockstep; assert not {'torch','tensorflow'} & sys.modules.keys()",
        ],
        check=True,
    )
    assert relative_loss_discrepancies([0.0], [2**-23]).tolist() == [1.0]
    # Updates 1 and 300 bracket the two central sorted values.
    result = _ensemble([2.0] + [0.0] * 150 + [1.0] * 148 + [3.0])
    assert (result.cross_score, result.status) == (0.5, "FAIL")
    assert median_discrepancy([0.0] * 299 + [2.0]) == 0.0
    assert _ensemble([2.0] * 151 + [0.0] * 149).status == "FAIL"
    assert median_discrepancy([100.0] + [0.0] * 299) == median_discrepancy([0.0] * 300)

    ranks = [upper_tail_rank(i, [j for j in range(20) if j != i]) for i in range(20)]
    assert sum(rank.status == "FAIL" for rank in ranks) == 1
    assert (ranks[-1].b, ranks[-1].p_value) == (0, 0.05)
    assert _ensemble([0.0] * 300).status == "PASS"
    tied_noise = [[1.0] * 300] + [[0.0] * 300 for _ in range(18)]
    assert _ensemble([1.0] * 300, tied_noise).status == "PASS"
    for count in (2, 7):
        assert upper_tail_rank(10.0, list(range(count))).status == "PASS"
        members = [(i, _trace([0.0] * 300)) for i in range(1, count + 1)]
        assert evaluate_lockstep(_trace([10.0] * 300), members).status == "INVALID"

    good = _trace([0.0] * 300)
    invalid = [
        good[:-1],
        [good[0], *good[2:], good[1]],
        [good[0], good[0], *good[2:]],
        _trace([float("nan")] + [0.0] * 299),
        _trace([float("inf")] + [0.0] * 299),
    ]
    members = [(i, good) for i in range(1, 20)]
    assert all(
        evaluate_lockstep(trace, members).status == "INVALID" for trace in invalid
    )
    assert evaluate_lockstep(good, [(1, good)] * 19).status == "INVALID"
    assert evaluate_lockstep(good, [*members[:-1], (19, good[:-1])]).status == "INVALID"
    with pytest.raises(InvalidEvidenceError):
        relative_loss_discrepancies([1.0], [1.0, 2.0])
    with pytest.raises(InvalidEvidenceError):
        median_discrepancy([0.0] * 299)
