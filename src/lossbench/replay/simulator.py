"""Replay lab: deterministic policy-only counterfactual simulation.

The flagship demo: "re-run last month's workload under a different risk
policy". Pure function of recorded DecisionEvents + a cost profile — NO LLM
calls, deterministic by construction. Escalating a case removes its business
loss (reviewed cases are corrected) at escalate_cost; unreviewed erroneous
cases pay K(severity).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from lossbench.ledger.store import AuditLedger
from lossbench.metrics.loss import severity_weighted_loss
from lossbench.policy.escalation import should_escalate
from lossbench.schema import (
    CostProfile,
    DecisionEvent,
    DecisionKind,
    PolicyBundle,
    Severity,
)


@dataclass
class ReplayOutcome:
    """Counterfactual comparison of two escalation thresholds."""

    before_loss: float
    after_loss: float
    before_review_load: float
    after_review_load: float
    total_before: float
    total_after: float
    per_case_diff: list[dict] = field(default_factory=list)


def _severity(event: DecisionEvent) -> Severity:
    """Severity lives in observed_outcome (risk_features is float-typed)."""
    outcome = event.observed_outcome or {}
    raw = outcome.get("severity") or event.risk_features.get("severity")
    if not isinstance(raw, str):
        return Severity.LOW
    try:
        return Severity(raw)
    except ValueError:
        return Severity.LOW


def _is_error(event: DecisionEvent) -> bool:
    """A recorded error counts as business loss unless the decision DENIED
    the action (a denied action never executes, so K cannot realize on it).
    ABSTAIN/VERIFY retain error semantics per their recorded outcome."""
    if event.decision == DecisionKind.DENY:
        return False
    outcome = event.observed_outcome or {}
    return outcome.get("error") is True


def _escalated(
    event: DecisionEvent, threshold: float, profile: CostProfile, guard: bool = False
) -> bool:
    """Whether the replayed policy sends this event to review.

    This is ``policy.escalation.should_escalate``. P(error) is read the way
    the engine reads it and a case with no estimate takes the engine's
    unknown-risk fail-safe. ``guard`` adds the engine's expected-loss guard.
    """
    return should_escalate(
        event.calibrated_probability,
        _severity(event),
        threshold,
        profile,
        expected_loss_guard=guard,
    )


def _loss(
    events: Sequence[DecisionEvent], threshold: float, profile: CostProfile, guard: bool = False
) -> float:
    """Business loss of unreviewed errors + review cost of escalated cases."""
    escalated = [_escalated(e, threshold, profile, guard) for e in events]
    unreviewed = [e for e, esc in zip(events, escalated, strict=True) if not esc]
    business = severity_weighted_loss(
        [_is_error(e) for e in unreviewed], [_severity(e) for e in unreviewed], profile
    )
    return business + sum(escalated) * profile.escalate_cost


def _review_load(
    events: Sequence[DecisionEvent], threshold: float, profile: CostProfile, guard: bool = False
) -> float:
    if not events:
        return 0.0
    return sum(1 for e in events if _escalated(e, threshold, profile, guard)) / len(events)


class ReplayLab:
    """Evaluates alternative escalation policies against recorded history."""

    def __init__(self, cost_profile: CostProfile, expected_loss_guard: bool = False):
        """``expected_loss_guard=True`` replays the rule ``PolicyEngine``
        executes, which also escalates when ``p * K > escalate_cost``. The
        default replays the threshold (plus the unknown-risk fail-safe) on
        its own, so on a case with ``p < threshold`` and a large expected
        loss it prices a decision the engine would not make
        (docs/DECISIONS.md D001)."""
        self.cost_profile = cost_profile
        self.expected_loss_guard = expected_loss_guard

    def simulate(
        self,
        events: Sequence[DecisionEvent],
        policy: PolicyBundle,
        new_threshold: float,
    ) -> ReplayOutcome:
        """Re-decide every event at `new_threshold` vs the policy's own
        threshold. Deterministic, no model calls."""
        before_tau = policy.escalation_threshold
        guard = self.expected_loss_guard
        before_loss = _loss(events, before_tau, self.cost_profile, guard)
        after_loss = _loss(events, new_threshold, self.cost_profile, guard)
        total_before = before_loss
        total_after = after_loss

        per_case: list[dict] = []
        for event in events:
            was_escalated = _escalated(event, before_tau, self.cost_profile, guard)
            is_escalated = _escalated(event, new_threshold, self.cost_profile, guard)
            if was_escalated != is_escalated:
                per_case.append(
                    {
                        "event_id": event.event_id,
                        "before": (
                            DecisionKind.ESCALATE.value if was_escalated else event.decision.value
                        ),
                        "after": (
                            DecisionKind.ESCALATE.value if is_escalated else event.decision.value
                        ),
                        "expected_loss": event.expected_loss,
                    }
                )

        return ReplayOutcome(
            before_loss=round(before_loss, 4),
            after_loss=round(after_loss, 4),
            before_review_load=round(
                _review_load(events, before_tau, self.cost_profile, guard), 4
            ),
            after_review_load=round(
                _review_load(events, new_threshold, self.cost_profile, guard), 4
            ),
            total_before=round(total_before, 4),
            total_after=round(total_after, 4),
            per_case_diff=per_case,
        )

    def simulate_with_ledger(
        self,
        ledger: AuditLedger,
        policy: PolicyBundle,
        new_threshold: float,
        limit: int = 500,
    ) -> ReplayOutcome:
        """Pull up to `limit` events (append order) from the ledger and simulate."""
        events = ledger.read_all(limit=limit)
        return self.simulate(events, policy, new_threshold)
