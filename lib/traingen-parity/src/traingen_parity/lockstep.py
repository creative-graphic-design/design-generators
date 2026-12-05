"""Framework-free scoring for the shared lockstep attribution rule."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple, TypeAlias

import numpy as np
from jaxtyping import Float

RULE_ID = "s3-lockstep-median-rank-v1"
UPDATES = tuple(range(1, 301))
SCORE_DEFINITION = "median relative discrepancy, updates 1-300, positions 150-151"
TracePoint: TypeAlias = tuple[int, float, float]


class RankResult(NamedTuple):
    """Upper-tail rank and its exact integer decision inputs."""

    b: int
    tie_count: int
    p_value: float
    status: Literal["PASS", "FAIL"]


@dataclass(frozen=True)
class EnsembleResult:
    """Scores and execution validity for one complete lockstep ensemble."""

    rule_id: str
    score_definition: str
    member_ids: tuple[int, ...]
    cross_score: float | None = None
    noise_scores: tuple[tuple[int, float], ...] = ()
    tie_count: int | None = None
    b: int | None = None
    p_value: float | None = None
    status: Literal["PASS", "FAIL", "INVALID"] = "INVALID"


class InvalidEvidenceError(ValueError):
    """Raised when a numeric trace cannot be scored."""


def relative_loss_discrepancies(
    base_losses: Sequence[float], other_losses: Sequence[float]
) -> Float[np.ndarray, "updates"]:
    """Compute the protocol's per-update relative loss discrepancy."""
    base = np.asarray(base_losses, dtype=np.float64)
    other = np.asarray(other_losses, dtype=np.float64)
    if base.ndim != 1 or other.shape != base.shape:
        raise InvalidEvidenceError("loss traces must match as 1D arrays")

    with np.errstate(over="ignore", invalid="ignore"):
        discrepancies = np.abs(other - base) / np.maximum(np.abs(base), 2**-23)

    if not np.isfinite(discrepancies).all():
        raise InvalidEvidenceError("relative discrepancies must be finite")

    return discrepancies


def median_discrepancy(
    discrepancies: Sequence[float] | Float[np.ndarray, "updates"],
) -> float:
    """Return the mean of sorted values 150 and 151 in the 300-update window."""
    values = np.asarray(discrepancies, dtype=np.float64)
    if values.shape != (300,) or not np.isfinite(values).all():
        raise InvalidEvidenceError("score requires 300 finite discrepancy values")

    ordered = np.sort(values)
    return float(ordered[149] * 0.5 + ordered[150] * 0.5)


def upper_tail_rank(cross_score: float, noise_scores: Sequence[float]) -> RankResult:
    """Rank a cross score against finite noise scores, counting ties conservatively."""
    noise = np.asarray(noise_scores, dtype=np.float64)
    cross = float(cross_score)
    if (
        noise.ndim != 1
        or not noise.size
        or not np.isfinite(cross)
        or not np.isfinite(noise).all()
    ):
        raise InvalidEvidenceError("rank requires finite scores and a noise member")

    b = int(np.count_nonzero(noise >= cross))
    numerator = b + 1
    denominator = int(noise.size) + 1
    rejected = numerator * 20 <= denominator
    ties = int(np.count_nonzero(noise == cross))
    return RankResult(
        b,
        ties,
        numerator / denominator,
        "FAIL" if rejected else "PASS",
    )


def _score_trace(trace: Sequence[TracePoint], name: str) -> float:
    if len(trace) != len(UPDATES):
        raise InvalidEvidenceError(f"{name} must contain exactly 300 updates")

    updates, bases, others = zip(*trace, strict=True)
    if updates != UPDATES or any(type(update) is not int for update in updates):
        raise InvalidEvidenceError(f"{name} updates must be ordered 1 through 300")

    return median_discrepancy(relative_loss_discrepancies(bases, others))


def _invalid(member_ids: tuple[int, ...]) -> EnsembleResult:
    return EnsembleResult(RULE_ID, SCORE_DEFINITION, member_ids)


def evaluate_lockstep(
    cross_trace: Sequence[TracePoint],
    noise_traces: Sequence[tuple[int, Sequence[TracePoint]]],
) -> EnsembleResult:
    """Score one cross trace against exactly the predeclared members 1 through 19."""
    try:
        member_ids = tuple(member_id for member_id, _ in noise_traces)
    except (TypeError, ValueError):
        return _invalid(())

    if (
        len(noise_traces) != 19
        or any(type(member_id) is not int for member_id in member_ids)
        or set(member_ids) != set(range(1, 20))
    ):
        return _invalid(member_ids)

    try:
        cross_score = _score_trace(cross_trace, "cross trace")
        scores = tuple(
            (member_id, _score_trace(trace, f"noise member {member_id}"))
            for member_id, trace in noise_traces
        )
        rank = upper_tail_rank(cross_score, [score for _, score in scores])
    except (TypeError, ValueError, OverflowError):
        return _invalid(member_ids)

    return EnsembleResult(
        RULE_ID,
        SCORE_DEFINITION,
        member_ids,
        cross_score,
        scores,
        rank.tie_count,
        rank.b,
        rank.p_value,
        rank.status,
    )
