"""Replay lab: deterministic policy-only counterfactual simulation.

The flagship demo: "re-run last month's workload under a different risk
policy". Pure function of recorded DecisionEvents + a cost profile — NO LLM
calls, deterministic by construction. Escalating a case costs
``escalate_cost``. By default replay preserves the historical perfect-review
semantics that an escalated erroneous case is corrected; that is an explicit
assumption, not evidence about human reviewers. ``review_miss_rate`` is a
bounded scenario input for sensitivity analysis: at rate r, an escalated
error still realizes fraction r of K(severity). It is never a measured
human-review effectiveness estimate.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from lossbench.economic import finite_nonnegative, validate_cost_profile_economics
from lossbench.ledger.store import AuditLedger
from lossbench.metrics.loss import severity_weighted_loss
from lossbench.policy.escalation import should_escalate
from lossbench.policy.severity import lookup_event_severity
from lossbench.schema import (
    CostProfile,
    DecisionEvent,
    DecisionKind,
    PolicyBundle,
    Severity,
)

REVIEW_MISS_RATE_NOTE = (
    "review_miss_rate is a scenario input only, not measured human-review "
    "effectiveness; 0.0 is the assumption that review corrects every "
    "escalated error"
)


class ReplaySeverityError(ValueError):
    """A recorded event has a present severity value replay cannot read."""

    def __init__(self, event_id: str, source: str | None) -> None:
        self.event_id = event_id
        self.severity_source = source
        super().__init__(
            f"event {event_id!r} has severity present in {source} but "
            "malformed or unknown; replay refuses to price it as LOW"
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
    review_miss_rate: float = 0.0
    perfect_review_assumption: bool = True
    review_miss_rate_note: str = REVIEW_MISS_RATE_NOTE


def _validate_review_miss_rate(value: float) -> float:
    rate = finite_nonnegative(value, name="review_miss_rate")
    if rate > 1.0:
        raise ValueError("review_miss_rate must be a finite number in [0.0, 1.0]")
    return rate


def _severity(event: DecisionEvent) -> Severity:
    """Resolve recorded severity under the engine's absent/present contract.

    No severity key anywhere is LOW, matching the documented engine default
    for an un-annotated case. A present malformed, non-string, or unknown
    value is not priced as LOW: replay refuses the record because any loss
    number would silently invent a severity.
    """
    lookup = lookup_event_severity(event.observed_outcome, event.risk_features)
    if lookup.severity is not None:
        return lookup.severity
    raise ReplaySeverityError(event.event_id, lookup.source)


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
    events: Sequence[DecisionEvent],
    threshold: float,
    profile: CostProfile,
    guard: bool = False,
    review_miss_rate: float = 0.0,
) -> float:
    """Business loss of errors + review cost of escalated cases.

    Unreviewed errors realize K(severity). Escalated errors realize
    ``review_miss_rate * K(severity)``; at the default miss rate of zero this
    exactly preserves the historical perfect-correction assumption. Every
    escalated case pays the review cost whether or not it was erroneous.
    """
    escalated = [_escalated(e, threshold, profile, guard) for e in events]
    unreviewed = [e for e, esc in zip(events, escalated, strict=True) if not esc]
    reviewed = [e for e, esc in zip(events, escalated, strict=True) if esc]
    unreviewed_business = severity_weighted_loss(
        [_is_error(e) for e in unreviewed], [_severity(e) for e in unreviewed], profile
    )
    missed_review_business = review_miss_rate * severity_weighted_loss(
        [_is_error(e) for e in reviewed], [_severity(e) for e in reviewed], profile
    )
    total = (
        unreviewed_business
        + missed_review_business
        + sum(escalated) * profile.escalate_cost
    )
    return finite_nonnegative(total, name="replay counterfactual loss")


def _review_load(
    events: Sequence[DecisionEvent], threshold: float, profile: CostProfile, guard: bool = False
) -> float:
    if not events:
        return 0.0
    return sum(1 for e in events if _escalated(e, threshold, profile, guard)) / len(events)


class ReplayLab:
    """Evaluates alternative escalation policies against recorded history."""

    def __init__(
        self,
        cost_profile: CostProfile,
        expected_loss_guard: bool = False,
        review_miss_rate: float = 0.0,
    ):
        """``expected_loss_guard=True`` replays the rule ``PolicyEngine``
        executes, which also escalates when ``p * K > escalate_cost``. The
        default replays the threshold (plus the unknown-risk fail-safe) on
        its own, so on a case with ``p < threshold`` and a large expected
        loss it prices a decision the engine would not make
        (docs/DECISIONS.md D001).

        ``review_miss_rate`` is a scenario input in [0, 1], not an empirical
        estimate of reviewer performance. The default 0.0 is explicitly the
        perfect-review assumption documented on every outcome.
        """
        validate_cost_profile_economics(cost_profile)
        self.cost_profile = cost_profile
        self.expected_loss_guard = expected_loss_guard
        self.review_miss_rate = _validate_review_miss_rate(review_miss_rate)

    def simulate(
        self,
        events: Sequence[DecisionEvent],
        policy: PolicyBundle,
        new_threshold: float,
        *,
        review_miss_rate: float | None = None,
    ) -> ReplayOutcome:
        """Re-decide every event at `new_threshold` vs the policy's own
        threshold. Deterministic, no model calls.

        Severity is validated for every event before any pricing. Present
        malformed/unknown severity raises ``ReplaySeverityError`` rather than
        being silently treated as LOW.
        """
        validate_cost_profile_economics(self.cost_profile)
        rate = (
            _validate_review_miss_rate(self.review_miss_rate)
            if review_miss_rate is None
            else _validate_review_miss_rate(review_miss_rate)
        )
        # Preflight severity resolution: no numeric comparison is emitted for
        # a batch whose records contain present-but-unreadable severity.
        for event in events:
            _severity(event)

        before_tau = policy.escalation_threshold
        guard = self.expected_loss_guard
        before_loss = _loss(events, before_tau, self.cost_profile, guard, rate)
        after_loss = _loss(events, new_threshold, self.cost_profile, guard, rate)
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
            review_miss_rate=rate,
            perfect_review_assumption=rate == 0.0,
            review_miss_rate_note=REVIEW_MISS_RATE_NOTE,
        )

    def simulate_review_miss_rate_sensitivity(
        self,
        events: Sequence[DecisionEvent],
        policy: PolicyBundle,
        new_threshold: float,
        miss_rates: Sequence[float],
    ) -> list[ReplayOutcome]:
        """Replay the same counterfactual under explicit miss-rate scenarios.

        The input rates are scenario values only. This method does not infer,
        fit, or evidence human-review effectiveness; it simply makes the
        sensitivity explicit and deterministic.
        """
        rates = [_validate_review_miss_rate(rate) for rate in miss_rates]
        return [
            self.simulate(events, policy, new_threshold, review_miss_rate=rate)
            for rate in rates
        ]

    def simulate_with_ledger(
        self,
        ledger: AuditLedger,
        policy: PolicyBundle,
        new_threshold: float,
        limit: int = 500,
        *,
        review_miss_rate: float | None = None,
    ) -> ReplayOutcome:
        """Pull up to `limit` events (append order) from the ledger and simulate."""
        events = ledger.read_all(limit=limit)
        return self.simulate(events, policy, new_threshold, review_miss_rate=review_miss_rate)
