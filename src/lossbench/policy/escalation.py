"""The one escalation rule, shared by the engine, the replay and the fit.

``PolicyEngine.decide`` (live decisions), ``ReplayLab`` (counterfactual
pricing of recorded decisions) and ``fit_escalation_threshold`` (choosing
tau from labelled history) used to carry three copies of "does this case go
to review?". They disagreed: the engine applied an expected-loss guard the
replay and the fit did not, and the engine read a NaN or out-of-range
P(error) as a number while the replay read it as "no estimate". A threshold
fitted or replayed under one rule was then run under another.

This module is the single copy. The rule, in order:

1. P(error) is normalised by ``p_error_or_none``. Missing, non-numeric,
   boolean, NaN, infinite or out-of-range values are all "no estimate".
2. No estimate: escalate HIGH and CRITICAL (unknown risk is not zero risk);
   let LOW and MEDIUM proceed.
3. With an estimate: escalate when ``p >= threshold`` or when the expected
   loss of proceeding, ``p * K(severity)``, exceeds ``escalate_cost``.

Nothing here reads whether the decision was in fact wrong.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from lossbench.schema import CostProfile, Severity, p_error_or_none

UNKNOWN_RISK_ESCALATES = (Severity.HIGH, Severity.CRITICAL)

REASON_UNKNOWN_RISK = "unknown_risk"
REASON_EXPECTED_LOSS = "expected_loss_guard"
REASON_THRESHOLD = "threshold"


@dataclass(frozen=True)
class EscalationVerdict:
    """Outcome of the shared rule for one case.

    ``p_error`` is the normalised estimate (None when there is none).
    ``expected_loss`` is ``p_error * K(severity)``, or None with no estimate.
    ``reason`` is None when the case proceeds.
    """

    escalate: bool
    reason: str | None
    p_error: float | None
    expected_loss: float | None


def escalation_verdict(
    p_error: Any,
    severity: Severity,
    threshold: float,
    cost_profile: CostProfile,
) -> EscalationVerdict:
    """Apply the shared escalation rule to one case."""
    p = p_error_or_none(p_error)
    if p is None:
        if severity in UNKNOWN_RISK_ESCALATES:
            return EscalationVerdict(True, REASON_UNKNOWN_RISK, None, None)
        return EscalationVerdict(False, None, None, None)
    expected_loss = p * cost_profile.cost(severity)
    if expected_loss > cost_profile.escalate_cost:
        return EscalationVerdict(True, REASON_EXPECTED_LOSS, p, expected_loss)
    if p >= threshold:
        return EscalationVerdict(True, REASON_THRESHOLD, p, expected_loss)
    return EscalationVerdict(False, None, p, expected_loss)


def should_escalate(
    p_error: Any,
    severity: Severity,
    threshold: float,
    cost_profile: CostProfile,
) -> bool:
    """Whether the shared rule sends this case to review."""
    return escalation_verdict(p_error, severity, threshold, cost_profile).escalate


__all__ = [
    "REASON_EXPECTED_LOSS",
    "REASON_THRESHOLD",
    "REASON_UNKNOWN_RISK",
    "UNKNOWN_RISK_ESCALATES",
    "EscalationVerdict",
    "escalation_verdict",
    "should_escalate",
]
