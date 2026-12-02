"""Threshold and model-tier fitting from labeled decision history."""

from __future__ import annotations

from collections.abc import Sequence

from lossbench.metrics.loss import severity_weighted_loss
from lossbench.policy.escalation import should_escalate
from lossbench.schema import CostProfile, Severity


def fit_escalation_threshold(
    probabilities: Sequence[float | None],
    errors: Sequence[bool],
    severities: Sequence[Severity],
    cost_profile: CostProfile,
    grid: int = 40,
    expected_loss_guard: bool = False,
) -> dict:
    """Grid-search tau in [0, 1] minimizing total severity-weighted policy cost.

    ``probabilities`` are P(error); None (or any value ``p_error_or_none``
    rejects) is "no estimate". Whether a case is escalated at a given tau is
    decided by ``policy.escalation.should_escalate``, so a case with no
    estimate takes the engine's unknown-risk fail-safe at every tau. With
    ``expected_loss_guard=True`` the engine's expected-loss guard applies
    too and the threshold is fitted for the policy the engine executes; the
    default fits the threshold on its own, as before (docs/DECISIONS.md
    D001). Cost per tau is the severity-weighted loss of unreviewed errors
    plus escalate_cost per escalated case. Returns {"best_threshold": float,
    "best_cost": float, "baseline_cost": float, "n": int} where
    baseline_cost is the never-escalate policy's loss. Ties go to the
    lowest tau.
    """
    if not (len(probabilities) == len(errors) == len(severities)):
        raise ValueError("probabilities, errors, and severities must have equal length")
    n = len(probabilities)
    if n == 0:
        raise ValueError("at least one labeled decision is required")

    def total_cost(tau: float) -> float:
        escalated = [
            should_escalate(
                p, sev, tau, cost_profile, expected_loss_guard=expected_loss_guard
            )
            for p, sev in zip(probabilities, severities, strict=True)
        ]
        loss = severity_weighted_loss(
            [err for err, esc in zip(errors, escalated, strict=True) if not esc],
            [sev for sev, esc in zip(severities, escalated, strict=True) if not esc],
            cost_profile,
        )
        return loss + cost_profile.escalate_cost * sum(escalated)

    costs = [(total_cost(i / grid), i / grid) for i in range(grid + 1)]
    best_cost, best_threshold = min(costs, key=lambda pair: pair[0])
    return {
        "best_threshold": best_threshold,
        "best_cost": best_cost,
        "baseline_cost": severity_weighted_loss(errors, severities, cost_profile),
        "n": n,
    }


def fit_model_tiers(
    p_error_by_model: dict[str, float],
    severity: Severity,
    cost_profile: CostProfile,
    base_cost: dict[str, float],
) -> dict[str, float]:
    """Calibrate model_tiers so bayes_route routing cost scales with model risk.

    Rule: tier(m) = max(0, p_error[m] * K(severity) * 0.5), the simplest
    consistent rule from the spec: a model's routing tier is half its expected
    error cost at the calibrated p_error, so routing is decided by risk rather
    than price. `base_cost` is accepted for the min-cost-advantage variant and
    is not used by this rule.
    """
    k = cost_profile.cost(severity)
    return {model: max(0.0, p_error * k * 0.5) for model, p_error in p_error_by_model.items()}
