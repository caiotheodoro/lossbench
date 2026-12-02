"""The one escalation rule, shared by the engine, the replay and the fit.

``PolicyEngine.decide`` (live decisions), ``ReplayLab`` (counterfactual
pricing of recorded decisions) and ``fit_escalation_threshold`` (choosing
tau from labelled history) used to carry three copies of "does this case go
to review?". This module is the single copy. The rule, in order:

1. P(error) is normalised by ``p_error_or_none``. Missing, non-numeric,
   boolean, NaN, infinite or out-of-range values are all "no estimate".
2. No estimate: escalate HIGH and CRITICAL (unknown risk is not zero risk);
   let LOW and MEDIUM proceed.
3. With an estimate: escalate when ``p >= threshold`` or, if the
   expected-loss guard is on, when ``p * K(severity)`` exceeds
   ``escalate_cost``.

Steps 1 and 2 are the same for every caller. The guard in step 3 is the one
part that still differs by default (docs/DECISIONS.md D001): the engine
always applies it; ``ReplayLab`` and ``fit_escalation_threshold`` apply it
only with ``expected_loss_guard=True``, because their published behaviour
and tests are the threshold alone. Pass ``True`` to price or fit the policy
the engine executes.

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
    *,
    expected_loss_guard: bool = True,
) -> EscalationVerdict:
    """Apply the shared escalation rule to one case.

    ``expected_loss_guard=False`` leaves out the ``p * K > escalate_cost``
    clause (step 3's second half). The engine always runs with the guard.
    """
    p = p_error_or_none(p_error)
    if p is None:
        if severity in UNKNOWN_RISK_ESCALATES:
            return EscalationVerdict(True, REASON_UNKNOWN_RISK, None, None)
        return EscalationVerdict(False, None, None, None)
    expected_loss = p * cost_profile.cost(severity)
    if expected_loss_guard and expected_loss > cost_profile.escalate_cost:
        return EscalationVerdict(True, REASON_EXPECTED_LOSS, p, expected_loss)
    if p >= threshold:
        return EscalationVerdict(True, REASON_THRESHOLD, p, expected_loss)
    return EscalationVerdict(False, None, p, expected_loss)


def should_escalate(
    p_error: Any,
    severity: Severity,
    threshold: float,
    cost_profile: CostProfile,
    *,
    expected_loss_guard: bool = True,
) -> bool:
    """Whether the shared rule sends this case to review."""
    return escalation_verdict(
        p_error, severity, threshold, cost_profile, expected_loss_guard=expected_loss_guard
    ).escalate


__all__ = [
    "REASON_EXPECTED_LOSS",
    "REASON_THRESHOLD",
    "REASON_UNKNOWN_RISK",
    "UNKNOWN_RISK_ESCALATES",
    "EscalationVerdict",
    "escalation_verdict",
    "should_escalate",
]
