"""Risk-coverage analysis: total loss vs escalation/review load."""

from __future__ import annotations

from collections.abc import Sequence

from lossbench.costs.review import c_human as profile_c_human
from lossbench.economic import finite_nonnegative, validate_cost_profile_economics
from lossbench.metrics._validation import unit_interval_real
from lossbench.metrics.loss import severity_weighted_loss
from lossbench.schema import CostProfile, Severity


def _reviewer_error_rate(value: float) -> float:
    rate = finite_nonnegative(value, name="reviewer_error_rate")
    if rate > 1.0:
        raise ValueError("reviewer_error_rate must be a finite number in [0.0, 1.0]")
    return rate


def risk_coverage_curve(
    probs: Sequence[float],
    errors: Sequence[bool],
    severities: Sequence[Severity],
    profile: CostProfile,
    n_points: int = 20,
    *,
    c_human: float | None = None,
    reviewer_error_rate: float = 0.0,
    error_costs: Sequence[float] | None = None,
) -> list[dict[str, float]]:
    """Total loss vs review load as the escalation threshold tau varies.

    Escalation policy: escalate (review) any decision with calibrated
    P(error) >= tau. Every escalated case pays ``c_human`` once. Unreviewed
    errors realize ``K(severity)``. Under the default perfect-review
    assumption an escalated error is corrected; ``reviewer_error_rate`` is an
    explicit scenario parameter in [0, 1] under which that fraction of the
    escalated error cost remains realized. It is not a measured reviewer
    effectiveness estimate.

    ``loss`` is the paper-section-4 cost-included total: business loss plus
    human-review cost. ``business_loss`` and ``review_cost`` are emitted
    separately so the decomposition is auditable. When ``c_human`` is None it
    is the canonical per-review cost from the cost profile YAML
    (``escalate_cost``). An empty input has no curve.

    By default each unreviewed error costs ``K(severity)``. Callers with exact
    outcome-class pricing may pass ``error_costs``, one finite nonnegative cost
    per row in input order; correct rows should carry zero there. This exact
    cost path is the single mechanism for sensitivity semantics such as pricing
    a reconciliation false-positive review at ``c_human`` rather than LOW.
    Probabilities fail closed unless every value is a finite non-boolean real
    in [0, 1].
    """
    if not (len(probs) == len(errors) == len(severities)):
        raise ValueError("probs, errors, severities must have equal length")
    if error_costs is not None and len(error_costs) != len(probs):
        raise ValueError("error_costs must have the same length as probs")
    validated_probs = [
        unit_interval_real(value, name=f"probs[{index}]") for index, value in enumerate(probs)
    ]
    exact_error_costs = (
        None
        if error_costs is None
        else [
            finite_nonnegative(value, name=f"error_costs[{index}]")
            for index, value in enumerate(error_costs)
        ]
    )
    if n_points < 1:
        raise ValueError("n_points must be >= 1")
    validate_cost_profile_economics(profile)
    review_cost_unit = (
        profile_c_human(profile)
        if c_human is None
        else finite_nonnegative(c_human, name="c_human")
    )
    reviewer_rate = _reviewer_error_rate(reviewer_error_rate)
    n = len(probs)
    if n == 0:
        return []
    curve: list[dict[str, float]] = []
    for i in range(n_points + 1):
        tau = i / n_points
        reviewed = [p >= tau for p in validated_probs]
        unreviewed_errors = [
            err for err, rev in zip(errors, reviewed, strict=True) if not rev
        ]
        unreviewed_sevs = [
            sev for sev, rev in zip(severities, reviewed, strict=True) if not rev
        ]
        reviewed_errors = [
            err for err, rev in zip(errors, reviewed, strict=True) if rev
        ]
        reviewed_sevs = [
            sev for sev, rev in zip(severities, reviewed, strict=True) if rev
        ]
        if exact_error_costs is None:
            unreviewed_loss = severity_weighted_loss(unreviewed_errors, unreviewed_sevs, profile)
            residual_reviewed_loss = reviewer_rate * severity_weighted_loss(
                reviewed_errors, reviewed_sevs, profile
            )
        else:
            unreviewed_loss = sum(
                cost
                for err, cost, rev in zip(errors, exact_error_costs, reviewed, strict=True)
                if err and not rev
            )
            residual_reviewed_loss = reviewer_rate * sum(
                cost
                for err, cost, rev in zip(errors, exact_error_costs, reviewed, strict=True)
                if err and rev
            )
        business_loss = unreviewed_loss + residual_reviewed_loss
        review_cost = sum(reviewed) * review_cost_unit
        curve.append(
            {
                "threshold": tau,
                "loss": business_loss + review_cost,
                "business_loss": business_loss,
                "review_cost": review_cost,
                "review_load": sum(reviewed) / n,
                "escalated": float(sum(reviewed)),
                "c_human": review_cost_unit,
                "reviewer_error_rate": reviewer_rate,
            }
        )
    return curve
