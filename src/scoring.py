"""Scoring rules for marginal, pairwise-joint, conditional, and cluster forecasting."""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Iterable, Mapping, Sequence

JointState = tuple[int, int]
JOINT_STATES: tuple[JointState, ...] = ((0, 0), (0, 1), (1, 0), (1, 1))
UNIFORM_PAIR_BRIER = 0.75  # (1 - 0.25)^2 + 3 * (0.25)^2


def _check_prob(p: float, name: str = "p") -> float:
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {p}")
    return float(p)


def _check_binary(y: int, name: str = "y") -> int:
    if y not in (0, 1):
        raise ValueError(f"{name} must be 0 or 1, got {y}")
    return int(y)


def brier_score(p: float, y: int) -> float:
    """Binary Brier score (p - y)^2. Strictly proper, lower is better."""
    p = _check_prob(p)
    y = _check_binary(y)
    return (p - y) ** 2


def log_score(p: float, y: int, eps: float = 1e-6) -> float:
    """Binary negative log-likelihood. Strictly proper, lower is better."""
    p = _check_prob(p)
    y = _check_binary(y)
    p_clip = min(max(p, eps), 1.0 - eps)
    return -(y * math.log(p_clip) + (1 - y) * math.log(1.0 - p_clip))


def brier_skill_score(model_brier: float, reference_brier: float) -> float:
    """Brier Skill Score: 1 - BS(model) / BS(reference). Higher is better."""
    if reference_brier <= 0.0:
        raise ValueError(f"reference_brier must be > 0, got {reference_brier}")
    return 1.0 - (model_brier / reference_brier)


def independent_joint(p_a: float, p_b: float) -> dict[JointState, float]:
    """Product distribution P_A x P_B over {(0,0), (0,1), (1,0), (1,1)}."""
    p_a = _check_prob(p_a, "p_a")
    p_b = _check_prob(p_b, "p_b")
    return {
        (0, 0): (1.0 - p_a) * (1.0 - p_b),
        (0, 1): (1.0 - p_a) * p_b,
        (1, 0): p_a * (1.0 - p_b),
        (1, 1): p_a * p_b,
    }


def _validate_joint(p_joint: Mapping[JointState, float], tol: float = 1e-6) -> dict[JointState, float]:
    out: dict[JointState, float] = {}
    total = 0.0
    for state in JOINT_STATES:
        if state not in p_joint:
            raise ValueError(f"Missing joint state {state}")
        val = _check_prob(p_joint[state], f"p_joint[{state}]")
        out[state] = val
        total += val
    if abs(total - 1.0) > tol:
        raise ValueError(f"Joint distribution must sum to 1, got {total}")
    return out


def pairwise_joint_brier(
    p_joint: Mapping[JointState, float],
    y_a: int,
    y_b: int,
) -> float:
    """4-state strictly proper Brier score on a coupled pair (Y_A, Y_B)."""
    dist = _validate_joint(p_joint)
    target = (_check_binary(y_a, "y_a"), _check_binary(y_b, "y_b"))
    return sum((dist[s] - (1.0 if s == target else 0.0)) ** 2 for s in JOINT_STATES)


def combinatorial_lift(
    joint_forecasts: Sequence[Mapping[JointState, float]],
    marginal_pairs: Sequence[tuple[float, float]],
    outcomes: Sequence[JointState],
    reference_brier: float = UNIFORM_PAIR_BRIER,
) -> dict[str, float]:
    """Compute pairwise joint Brier and combinatorial lift BSS_pair(P_joint) - BSS_pair(P_i x P_j)."""
    if not (len(joint_forecasts) == len(marginal_pairs) == len(outcomes)):
        raise ValueError("joint_forecasts, marginal_pairs, and outcomes must have equal length")
    if not outcomes:
        raise ValueError("At least one coupled pair is required")

    joint_scores = [
        pairwise_joint_brier(pj, ya, yb)
        for pj, (ya, yb) in zip(joint_forecasts, outcomes)
    ]
    ind_scores = [
        pairwise_joint_brier(independent_joint(pa, pb), ya, yb)
        for (pa, pb), (ya, yb) in zip(marginal_pairs, outcomes)
    ]
    mean_joint = sum(joint_scores) / len(joint_scores)
    mean_ind = sum(ind_scores) / len(ind_scores)
    bss_joint = brier_skill_score(mean_joint, reference_brier)
    bss_ind = brier_skill_score(mean_ind, reference_brier)
    return {
        "joint_brier": mean_joint,
        "independent_brier": mean_ind,
        "bss_joint": bss_joint,
        "bss_independent": bss_ind,
        "combinatorial_lift": bss_joint - bss_ind,
    }


def called_off_conditional_brier(
    p_b_given_a: float,
    y_a: int,
    y_b: int,
    condition_value: int = 1,
) -> float | None:
    """Called-off conditional Brier score for P(B=1 | A=condition_value).

    Returns (p_b_given_a - y_b)^2 when y_a == condition_value, else None (called off).
    In expectation, E[I(A=c) * (q - B)^2] = P(A=c) * E[(q - B)^2 | A=c], which is
    uniquely minimized at q = P(B=1 | A=c), making this strictly proper whenever P(A=c) > 0.
    """
    p_b_given_a = _check_prob(p_b_given_a, "p_b_given_a")
    y_a = _check_binary(y_a, "y_a")
    y_b = _check_binary(y_b, "y_b")
    condition_value = _check_binary(condition_value, "condition_value")
    if y_a != condition_value:
        return None
    return (p_b_given_a - y_b) ** 2


def aggregate_called_off_conditional_brier(
    forecasts: Sequence[float],
    y_a_list: Sequence[int],
    y_b_list: Sequence[int],
    condition_value: int = 1,
) -> dict[str, float | int | None]:
    """Aggregate called-off conditional Brier scores across a set of conditional markets."""
    if not (len(forecasts) == len(y_a_list) == len(y_b_list)):
        raise ValueError("Input sequences must have equal length")
    triggered_scores: list[float] = []
    unconditional_sum = 0.0
    for q, ya, yb in zip(forecasts, y_a_list, y_b_list):
        sc = called_off_conditional_brier(q, ya, yb, condition_value=condition_value)
        if sc is not None:
            triggered_scores.append(sc)
            unconditional_sum += sc
    n = len(forecasts)
    return {
        "n_total": n,
        "n_triggered": len(triggered_scores),
        "n_called_off": n - len(triggered_scores),
        "mean_triggered_brier": (
            sum(triggered_scores) / len(triggered_scores) if triggered_scores else None
        ),
        "mean_called_off_zero_brier": unconditional_sum / n if n else None,
    }


def cluster_joint_nll(realized_joint_prob: float, eps: float = 1e-9) -> float:
    """Negative log-likelihood of the realized binary vector in a cluster."""
    p = _check_prob(realized_joint_prob, "realized_joint_prob")
    return -math.log(max(p, eps))


def cluster_joint_perplexity(
    realized_joint_probs: Iterable[float],
    eps: float = 1e-9,
) -> float:
    """Geometric-mean perplexity exp(mean(-log P(y_cluster))) across clusters."""
    probs = list(realized_joint_probs)
    if not probs:
        raise ValueError("At least one cluster probability is required")
    mean_nll = sum(cluster_joint_nll(p, eps=eps) for p in probs) / len(probs)
    return math.exp(mean_nll)


def _parse_iso_date(d: str | date) -> date:
    if isinstance(d, date):
        return d
    return date.fromisoformat(d)


def time_weighted_score(
    dated_scores: Sequence[tuple[str | date, float]],
    created_at: str | date,
    resolution_date: str | date,
) -> float:
    """Compute time-weighted average score over [created_at, resolution_date - 1] (inclusive).

    Uses last-observation-carried-forward (step function) over every calendar day in the
    strictly ex-ante window [created_at, resolution_date - 1 day]. Forecasts on or after
    resolution_date are ignored to prevent ex-post leakage.
    """
    start = _parse_iso_date(created_at)
    res = _parse_iso_date(resolution_date)
    end = res - timedelta(days=1)
    if end < start:
        raise ValueError(
            f"Empty ex-ante window: created_at={start.isoformat()} must be < resolution_date={res.isoformat()}"
        )

    parsed = sorted((_parse_iso_date(d), float(s)) for d, s in dated_scores)
    # Keep only forecasts strictly before resolution_date
    valid = [(d, s) for d, s in parsed if d <= end]
    if not valid:
        raise ValueError("No valid ex-ante forecasts before resolution_date")

    # Determine initial score on `start`: latest forecast on or before `start`,
    # or if first forecast arrives after `start`, start averaging from that day.
    prior = [s for d, s in valid if d <= start]
    updates: dict[date, float] = {}
    for d, s in valid:
        if d >= start:
            updates[d] = s  # latest score on date d wins

    total_score = 0.0
    active_days = 0
    current_score: float | None = prior[-1] if prior else None
    cur = start
    while cur <= end:
        if cur in updates:
            current_score = updates[cur]
        if current_score is not None:
            total_score += current_score
            active_days += 1
        cur += timedelta(days=1)

    if active_days == 0:
        raise ValueError("No active forecast days in [created_at, resolution_date - 1]")
    return total_score / active_days
