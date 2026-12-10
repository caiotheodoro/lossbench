"""Replay severity resolution and explicit human-review scenario semantics."""

from __future__ import annotations

import math
from datetime import datetime

import pytest

from lossbench.costs.registry import load_cost_profile
from lossbench.policy.severity import lookup_severity
from lossbench.replay.simulator import ReplayLab, ReplaySeverityError
from lossbench.schema import CostProfile, DecisionEvent, DecisionKind, PolicyBundle, Severity

PROFILE = load_cost_profile("reconciliation")


def _event(
    event_id: str = "e",
    *,
    p: float = 0.9,
    severity=Severity.HIGH,
    error: bool = True,
    outcome_marker: str = "value",
) -> DecisionEvent:
    outcome = {"error": error}
    if outcome_marker == "value":
        outcome["severity"] = severity
    elif outcome_marker != "absent":  # pragma: no cover - defensive against bad test edits
        raise AssertionError(outcome_marker)
    return DecisionEvent(
        event_id=event_id,
        trace_id="t",
        trajectory_id="tr",
        task_id="task",
        timestamp=datetime(2026, 8, 1),
        input_snapshot_hash="i",
        prompt_hash="p",
        model_id="m",
        calibrated_probability=p,
        risk_features={},
        observed_outcome=outcome,
        decision=DecisionKind.ALLOW,
        policy_id="pol",
        cost_model_id="reconciliation",
    )


def _policy(threshold: float) -> PolicyBundle:
    return PolicyBundle(
        id="pol", cost_model_id="reconciliation", escalation_threshold=threshold
    )


def test_shared_severity_lookup_matches_the_engine_contract():
    assert lookup_severity({}).severity is Severity.LOW
    assert lookup_severity({"severity": " critical "}).severity is Severity.CRITICAL
    for raw in ("SEV1", "", None, 4, True, ["HIGH"]):
        lookup = lookup_severity({"severity": raw})
        assert lookup.present is True
        assert lookup.severity is None


def test_replay_absent_severity_keeps_the_documented_low_default():
    event = _event(outcome_marker="absent", p=0.0, error=True)
    outcome = ReplayLab(PROFILE).simulate([event], _policy(0.9), 0.9)
    assert outcome.after_review_load == 0.0
    assert outcome.after_loss == pytest.approx(PROFILE.cost(Severity.LOW))


@pytest.mark.parametrize("raw", ["SEV1", "", None, 4, 1.0, True, ["HIGH"], {"x": 1}])
def test_replay_refuses_present_malformed_or_unknown_severity(raw):
    event = _event(severity=raw)
    with pytest.raises(ReplaySeverityError, match="refuses to price it as LOW"):
        ReplayLab(PROFILE).simulate([event], _policy(0.9), 0.9)


def test_replay_normalizes_miscased_valid_severity():
    event = _event(severity=" critical ", p=0.0)
    outcome = ReplayLab(PROFILE).simulate([event], _policy(0.9), 0.9)
    assert outcome.after_loss == pytest.approx(PROFILE.cost(Severity.CRITICAL))


def test_malformed_outcome_severity_does_not_fall_through_to_risk_features():
    event = _event(severity=None)
    event.risk_features["severity"] = "LOW"  # legacy location; must not rescue a bad present value
    with pytest.raises(ReplaySeverityError):
        ReplayLab(PROFILE).simulate([event], _policy(0.9), 0.9)


def test_default_review_semantics_are_labelled_as_a_perfect_review_assumption():
    outcome = ReplayLab(PROFILE).simulate([_event()], _policy(0.5), 0.95)
    assert outcome.review_miss_rate == 0.0
    assert outcome.perfect_review_assumption is True
    assert "scenario input" in outcome.review_miss_rate_note
    assert "assumption" in outcome.review_miss_rate_note
    assert "not measured human-review effectiveness" in outcome.review_miss_rate_note
    assert outcome.before_loss == pytest.approx(PROFILE.escalate_cost)


def test_review_miss_rate_prices_residual_loss_in_escalated_errors():
    # At threshold 0.5 the p=0.9 HIGH error is escalated. Perfect review
    # leaves only the $1 review cost; a 25% miss-rate scenario leaves $2.5
    # of the $10 severity cost in addition to that review cost.
    perfect = ReplayLab(PROFILE).simulate([_event()], _policy(0.5), 0.95)
    missed = ReplayLab(PROFILE).simulate(
        [_event()], _policy(0.5), 0.95, review_miss_rate=0.25
    )
    assert perfect.before_loss == pytest.approx(1.0)
    assert missed.before_loss == pytest.approx(3.5)
    assert missed.review_miss_rate == pytest.approx(0.25)
    assert missed.perfect_review_assumption is False


def test_review_miss_rate_sensitivity_is_explicit_and_ordered():
    outcomes = ReplayLab(PROFILE).simulate_review_miss_rate_sensitivity(
        [_event()], _policy(0.5), 0.95, [0.0, 0.5, 1.0]
    )
    assert [outcome.review_miss_rate for outcome in outcomes] == [0.0, 0.5, 1.0]
    assert [outcome.before_loss for outcome in outcomes] == pytest.approx([1.0, 6.0, 11.0])
    assert all("scenario input" in outcome.review_miss_rate_note for outcome in outcomes)


@pytest.mark.parametrize("rate", [-0.01, 1.01, math.nan, math.inf, -math.inf, True, "0.5"])
def test_review_miss_rate_bounds_fail_closed(rate):
    with pytest.raises(ValueError):
        ReplayLab(PROFILE, review_miss_rate=rate)
    with pytest.raises(ValueError):
        ReplayLab(PROFILE).simulate([_event()], _policy(0.5), 0.95, review_miss_rate=rate)
    with pytest.raises(ValueError):
        ReplayLab(PROFILE).simulate_review_miss_rate_sensitivity(
            [_event()], _policy(0.5), 0.95, [rate]
        )


def test_replay_constructor_rejects_nonfinite_or_negative_cost_profile_economics():
    bad = CostProfile(
        id="bad",
        description="bad",
        severity_costs={"LOW": 0.2, "MEDIUM": 1.0, "HIGH": 10.0, "CRITICAL": 50.0},
        escalate_cost=math.inf,
    )
    with pytest.raises(ValueError, match="invalid economic inputs"):
        ReplayLab(bad)
